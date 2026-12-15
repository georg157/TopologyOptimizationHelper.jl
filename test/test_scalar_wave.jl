# ScalarWave physics (TE, acoustics): the design enters the stiffness K(ε) and the mass.

@testset "$name ($(D)D)" for D in (1, 2),
    (name, make, εmax) in (
        ("TE", g -> TEHelmholtz(g; ω_pml = ω), 6.0),
        ("acoustic", g -> AcousticHelmholtz(g; ω_pml = ω, ρ_solid = 3.0, κ_solid = 0.5), 2.0),
    )

    rng = MersenneTwister(7)
    g = D == 1 ? Grid(3.0; resolution = 20) : Grid((1.6, 1.6); resolution = 10)
    P = make(g)
    n = parameter_length(P)
    ε = ComplexF64.(1 .+ (εmax - 1) .* rand(rng, n)) .+ 0.01im
    K, M = stiffness(P, ε), mass(P, ε)
    @test norm(K - transpose(K)) <= 1e-12 * norm(K)          # complex symmetric
    @test norm(M - transpose(M)) == 0
    # air/vacuum: the scalar Laplacian
    @test stiffness(P, ones(ComplexF64, n)) ≈ laplacian(g, ω)
    # VJPs = ∂(aᵀK(ε)c)/∂ε and ∂(aᵀM(ε)c)/∂ε (holomorphic)
    a, c = randn(rng, ComplexF64, n), randn(rng, ComplexF64, n)
    δ = randn(rng, ComplexF64, n)
    h = 1e-6
    for (op, vjp) in ((stiffness, stiffness_vjp), (mass, mass_vjp))
        q(ε) = transpose(a) * op(P, ε) * c
        @test (q(ε .+ h .* δ) - q(ε .- h .* δ)) / 2h ≈ sum(vjp(P, ε, a, c) .* δ) rtol = 1e-6
    end
    # LDOS and resonance gradients through the generic adjoint code
    b = ComplexF64.(point_source(g, center(g)))
    L, gL, _, _ = ldos_gradient(P, ε, ω, b)
    @test check_gradient(e -> ldos(P, e, ω, b), gL, ε; rng)
    r = resonance(P, ε, ω)
    gω = resonance_gradient(P, ε, r)
    fω(e) = real(resonance(P, e, real(r.ω); u_prev = r.u).ω)
    @test check_gradient(fω, gω, ε; rng)
end

@testset "ScalarWave(c = 1, m = ε) is ScalarHelmholtz" begin
    g = Grid((1.6, 1.6); resolution = 10)
    P = ScalarWave(g; ω_pml = ω, coefficient = (e -> one(e), e -> zero(e)), mass = (e -> e, e -> one(e)))
    ε = ComplexF64.(1 .+ 5rand(MersenneTwister(3), length(g)))
    @test system_matrix(P, ε, 1.1ω) ≈ system_matrix(ScalarHelmholtz(g; ω_pml = ω), ε, 1.1ω)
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

@testset "3D scalar Helmholtz: exact free-space LDOS" begin
    # unit nodal source ≈ a point source of strength h³: LDOS → h³ Im G(0) = h³ k/4π
    g = Grid((1.5, 1.5, 1.5); resolution = 8, dpml = 0.75)
    P = ScalarHelmholtz(g; ω_pml = ω)
    K = stiffness(P, nothing)
    @test norm(K - transpose(K)) <= 1e-12 * norm(K)
    L = ldos(P, ones(ComplexF64, length(g)), ω, point_source(g, center(g)))
    @test L ≈ prod(g.h) * ω / 4π rtol = 0.1
end
