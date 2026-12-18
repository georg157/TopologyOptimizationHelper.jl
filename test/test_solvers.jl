# Phase 1 machinery: one factorization per design, shifted solves, fast mode tracking,
# threaded multistart. Accuracy is always compared against direct sparse LU.

ω = 2π

@testset "ShiftedSolver accuracy (incl. Q ≈ 4e7)" begin
    g = Grid(5.0; resolution = 50)
    P = ScalarHelmholtz(g; ω_pml = ω)
    b = ComplexF64.(point_source(g, center(g)))
    ε = ComplexF64[fabry_perot_permittivity(5.0, x) for x in coordinates(g)[1]]
    r = resonance(P, ε, ω)
    @test quality_factor(r) > 1e7
    ωr = real(r.ω)
    direct(w, rhs) = lu(system_matrix(P, ε, w)) \ rhs
    for (σ, ωL) in ((ω, ωr), (ωr * (1 + 1e-6), ωr), (ωr, ωr * (1 + 1e-3)), (ω, 1.01ω), (ω, ω))
        S = ShiftedSolver(P, ε, σ)
        x = solve(S, ωL, b)
        xd = direct(ωL, b)
        # LDOS agrees to the conditioning of the problem (~Q ε_machine)
        @test imag(dot(b, x)) ≈ imag(dot(b, xd)) rtol = 1e-8
        @test S.stats[:refactor] == 0
    end
    # forced fallback path is still exact
    S = ShiftedSolver(P, ε, ω; max_refinements = 0, backward_tol = 0.0)
    @test solve(S, ωr, b) ≈ direct(ωr, b) rtol = 1e-10
    @test S.stats[:refactor] == 1
    # gradients through the shared solver equal the direct-LU gradients
    S = ShiftedSolver(P, ε, ω)
    Ls, gs, ws, _ = ldos_gradient(P, ε, ωr, b; solver = S)
    Ld, gd, wd, _ = ldos_gradient(P, ε, ωr, b)
    # At Q ≈ 4e7 the problem's own conditioning limits agreement between any two solvers:
    # compare at the natural scales (gradients normwise; ∂L/∂ω, which vanishes at the
    # peak, against L·Q/ω).
    Q = quality_factor(r)
    @test Ls ≈ Ld rtol = 1e-8
    @test norm(gs - gd) <= 1e-6 * norm(gd)
    @test abs(ws - wd) <= 1e-6 * Ld * Q / ωr
    # with the resonance's pole term deflated: same answers, fewer refinement solves
    S = ShiftedSolver(P, ε, ω)
    S.mode = (r.ω^2, r.u, TOH._bilinear_mass(P, ε, r.u, r.u))
    Lm, gm, wm, _ = ldos_gradient(P, ε, ωr, b; solver = S)
    @test Lm ≈ Ld rtol = 1e-8
    @test norm(gm - gd) <= 1e-6 * norm(gd)
    @test abs(wm - wd) <= 1e-6 * Ld * Q / ωr
end

@testset "fast mode tracking = full overlap rule" begin
    g = Grid((1.6, 1.6); resolution = 10)
    d = DesignRegion(g, box_mask(g, (1.0, 1.0)); ε_max = 8)
    P = ScalarHelmholtz(g; ω_pml = ω)
    rng = MersenneTwister(7)
    ε = permittivity(d, rand(rng, length(d)))
    r0 = resonance(P, ε, ω)
    ε2 = permittivity(d, clamp.(density_from_permittivity(d, ε) .+ 0.02 .* randn(rng, length(d)), 0, 1))
    fast = resonance(P, ε2, real(r0.ω); u_prev = r0.u)
    full = resonance(P, ε2, real(r0.ω); u_prev = r0.u, accept_overlap = 2.0)   # never accept fast path
    @test fast.ω ≈ full.ω rtol = 1e-12
    @test abs(dot(fast.u, full.u)) ≈ 1 rtol = 1e-8
end

@testset "one factorization per evaluation, symbolic reuse" begin
    g = Grid((1.6, 1.6); resolution = 10)
    d = DesignRegion(g, box_mask(g, (1.0, 1.0)); ε_max = 6)
    c = CavityProblem(g, d, point_source(g, center(g)), ω)
    ev = CavityEvaluator(c)
    p = fill(0.5, length(d))
    evaluate!(ev, p)
    F1 = ev.factorization
    evaluate!(ev, p .+ 0.01)
    @test ev.factorization === F1                       # reused object (lu!)
    @test ev.solver_stats[:evaluations] == 2
    @test ev.solver_stats[:refactor] == 0
    @test ev.solver_stats[:direct] + ev.solver_stats[:gmres] >= 2
end

@testset "threaded multistart = sequential" begin
    g = Grid(2.0; resolution = 20)
    d = DesignRegion(g, box_mask(g, 1.6); ε_max = 12)
    c = CavityProblem(g, d, point_source(g, center(g)), ω)
    starts = [fill(x, length(d)) for x in (0.3, 0.5, 0.7)]
    par = optimize_multistart(c, starts; maxeval = 60)
    seq = [optimize_cavity(c, s; maxeval = 60) for s in starts]
    @test length(par) == 3
    @test [r.value for r in par] ≈ [r.value for r in seq] rtol = 1e-10
    @info "multistart ran on $(Threads.nthreads()) thread(s)"
end

@testset "modal LDOS = LDOS at high Q" begin
    g = Grid(10.0; resolution = 40)
    P = ScalarHelmholtz(g; ω_pml = ω)
    b = ComplexF64.(point_source(g, center(g)))
    for periods in (3, 6)
        ε = ComplexF64[fabry_perot_permittivity(10.0, x; n = periods) for x in coordinates(g)[1]]
        r = resonance(P, ε, ω; tol = 1e-12)
        @test modal_ldos(P, ε, r, b) ≈ ldos(P, ε, real(r.ω), b) rtol = 1e-6   # background is O(1/Q)
        # shared factorization (as in evaluate!) gives the same gradient as a fresh one
        S = ShiftedSolver(P, ε, ω)
        L1, g1, _, f1 = modal_ldos_gradient(P, ε, r, b; F = S.F, σ = S.σ)
        L2, g2, _, f2 = modal_ldos_gradient(P, ε, r, b)
        @test !f1 && !f2
        @test norm(g1 - g2) <= 1e-6 * norm(g2)
    end
end

@testset "averaged LDOS = Lorentzian average of the LDOS" begin
    g = Grid(5.0; resolution = 30)
    P = ScalarHelmholtz(g; ω_pml = ω)
    b = ComplexF64.(point_source(g, center(g)))
    ε = ComplexF64[fabry_perot_permittivity(5.0, x; n = 2) for x in coordinates(g)[1]]   # Q ≈ 2.5e3
    Qbw = 100.0
    Γ = ω / 2Qbw
    N = 4000                                       # ω′ = ω + Γ tan θ makes the weight uniform in θ
    θs = range(-π / 2, π / 2; length = N + 2)[2:(end - 1)]
    avg = sum(ldos(P, ε, ω + Γ * tan(θ), b) for θ in θs) / N
    # agreement up to O(1/q_bandwidth): the PML is stretched at a fixed ω_pml
    @test averaged_ldos(P, ε, ω, b; q_bandwidth = Qbw) ≈ avg rtol = 2e-2
    # saturation: a Q ≈ 4e7 cavity gains nothing beyond Q_eff ≈ q_bandwidth
    εhi = ComplexF64[fabry_perot_permittivity(5.0, x) for x in coordinates(g)[1]]
    r = resonance(P, εhi, ω)
    lo = averaged_ldos(P, εhi, real(r.ω), b; q_bandwidth = 1e3)
    hi = averaged_ldos(P, εhi, real(r.ω), b; q_bandwidth = 1e4)
    @test 5 < hi / lo < 15                         # ∝ q_bandwidth, not ∝ Q ≈ 4e7
    @test averaged_ldos(P, εhi, real(r.ω), b; q_bandwidth = 1e3) < 1e-3 * ldos(P, εhi, real(r.ω), b)
end

@testset "refine_resonance reaches round-off from a far shift" begin
    # 2D, random design: under :nearest the shift is the target ω, and another mode is closer
    # to it than the selected one, so inverse iteration alone stalls near 1e-10
    g = Grid((1.6, 1.6); resolution = 10)
    d = DesignRegion(
        g,
        box_mask(g, (1.0, 1.0));
        ε_max = 6 + 0.01im,
        filter_radius = 0.15,
        projection = TanhProjection(4.0),
    )
    P = ScalarHelmholtz(g; ω_pml = 2π)
    ε = permittivity(d, 0.3 .+ 0.4rand(MersenneTwister(5), length(d)))
    r = resonance(P, ε, 2π)
    F = lu(system_matrix(P, ε, 2π))
    K = stiffness(P, ε)
    rel(x) = norm(K * x.u - x.ω^2 * (mass(P, ε) * x.u)) / norm(K * x.u)
    @test rel(TopologyOptimizationHelper.refine_resonance(P, ε, r, F; newton = 0)) > 1e-11
    @test rel(TopologyOptimizationHelper.refine_resonance(P, ε, r, F)) < 1e-13
end

import Pardiso   # loads the extension, which selects Pardiso (`using` would clash: Pardiso exports `solve`)

@testset "linear solver backends (UMFPACK, Pardiso extension)" begin
    # loading Pardiso selected it (multi-core machine)
    Sys.CPU_THREADS > 1 && @test TopologyOptimizationHelper._FACTORIZE[] !== TopologyOptimizationHelper._umfpack
    set_linear_solver!(:umfpack)
    @test TopologyOptimizationHelper._FACTORIZE[] === TopologyOptimizationHelper._umfpack
    @test_throws ArgumentError set_linear_solver!(:nonsense)
    g = Grid((2.0, 2.0); resolution = 12)
    design = DesignRegion(g, box_mask(g, (1.4, 1.4)); ε_max = 6 + 1e-4im, filter_radius = 0.1)
    c = CavityProblem(g, design, point_source(g, center(g) .+ (0.3, -0.2)), ω)
    rng = MersenneTwister(5)
    p1, p2 = rand(rng, length(design)), rand(rng, length(design))
    ε1, ε2 = permittivity(design, p1), permittivity(design, p2)
    b = ComplexF64.(c.source)
    direct(ε, w) = lu(system_matrix(c.physics, ε, w)) \ b
    @test set_linear_solver!(:pardiso; threads = 2) == :pardiso
    try
        S = ShiftedSolver(c.physics, ε1, ω)
        @test solve(S, ω, b) ≈ direct(ε1, ω) rtol = 1e-10
        @test solve(S, 1.01ω, b) ≈ direct(ε1, 1.01ω) rtol = 1e-8          # shifted, refined
        S2 = ShiftedSolver(c.physics, ε2, ω; F = S.F)                      # numerical phase only
        @test S2.F === S.F
        @test solve(S2, ω, b) ≈ direct(ε2, ω) rtol = 1e-10
        # the same optimization as with UMFPACK, to round-off along a short run
        rp = optimize_grey(c, fill(0.5, length(design)); maxeval = 30)
        set_linear_solver!(:umfpack)
        ru = optimize_grey(c, fill(0.5, length(design)); maxeval = 30)
        @test rp.value ≈ ru.value rtol = 1e-6
    finally
        set_linear_solver!(:umfpack)
    end
end
