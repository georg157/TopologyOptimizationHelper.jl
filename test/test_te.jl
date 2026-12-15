# TE (H_z) physics: the design enters the stiffness K(ε), not the mass.

@testset "TE Helmholtz ($(D)D)" for D in (1, 2)
    rng = MersenneTwister(7)
    g = D == 1 ? Grid(3.0; resolution = 20) : Grid((1.6, 1.6); resolution = 10)
    P = TEHelmholtz(g; ω_pml = ω)
    n = parameter_length(P)
    ε = ComplexF64.(1 .+ 5rand(rng, n)) .+ 0.01im
    K = stiffness(P, ε)
    @test norm(K - transpose(K)) <= 1e-12 * norm(K)          # complex symmetric
    # vacuum: same operator as the scalar Laplacian
    @test stiffness(P, ones(ComplexF64, n)) ≈ laplacian(g, ω)
    # stiffness_vjp = ∂(aᵀK(ε)c)/∂ε (holomorphic)
    a, c = randn(rng, ComplexF64, n), randn(rng, ComplexF64, n)
    q(ε) = transpose(a) * stiffness(P, ε) * c
    gv = stiffness_vjp(P, ε, a, c)
    δ = randn(rng, ComplexF64, n)
    h = 1e-6
    @test (q(ε .+ h .* δ) - q(ε .- h .* δ)) / 2h ≈ sum(gv .* δ) rtol = 1e-6
    # LDOS and resonance gradients through the generic adjoint code
    b = ComplexF64.(point_source(g, center(g)))
    L, gL, _, _ = ldos_gradient(P, ε, ω, b)
    @test check_gradient(e -> ldos(P, e, ω, b), gL, ε; rng)
    r = resonance(P, ε, ω)
    gω = resonance_gradient(P, ε, r)
    fω(e) = real(resonance(P, e, real(r.ω); u_prev = r.u).ω)
    @test check_gradient(fω, gω, ε; rng)
end

@testset "TE cavity end to end" begin
    rng = MersenneTwister(8)
    g = Grid((1.6, 1.6); resolution = 10)
    d = DesignRegion(
        g,
        box_mask(g, (1.0, 1.0));
        ε_max = 6 + 0.01im,
        filter_radius = 0.15,
        projection = TanhProjection(4.0),
    )
    c = CavityProblem(TEHelmholtz(g; ω_pml = ω), d, point_source(g, center(g)), ω)
    p0 = 0.3 .+ 0.4rand(rng, length(d))
    for objective in (:fixed_frequency_ldos, :resonant_ldos)
        ev = CavityEvaluator(c; objective, logscale = true)
        set_reference!(ev, resonance(c.physics, permittivity(d, p0), ω))
        e = evaluate!(ev, p0)
        f(p) = (ev.last = nothing; evaluate!(ev, p).objective)
        fc(p) = (ev.last = nothing; evaluate!(ev, p).constraint)
        @test check_gradient(f, e.objective_gradient, p0; rng, h = 1e-6, rtol = 1e-4)
        @test check_gradient(fc, e.constraint_gradient, p0; rng, h = 1e-6, rtol = 1e-4)
    end
end
