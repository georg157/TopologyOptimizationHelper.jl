# ScalarWave physics (TE, acoustics): the design enters the stiffness K(ε) and the mass.

ω = 2π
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
    # the Padé source pole is holomorphic in ε: Re(w δω̂) checks real and imaginary parts
    _, gω̂ = source_pole(P, ε, ω, b)
    for w in (1.0, 1.0im)
        @test check_gradient(e -> real(w * source_pole(P, e, ω, b)[1]), w .* gω̂, ε; rng, h = 1e-7, rtol = 1e-5)
    end
end

@testset "ScalarWave(c = 1, m = ε) is ScalarHelmholtz" begin
    g = Grid((1.6, 1.6); resolution = 10)
    P = ScalarWave(g; ω_pml = ω, coefficient = (e -> one(e), e -> zero(e)), mass = (e -> e, e -> one(e)))
    ε = ComplexF64.(1 .+ 5rand(MersenneTwister(3), length(g)))
    @test system_matrix(P, ε, 1.1ω) ≈ system_matrix(ScalarHelmholtz(g; ω_pml = ω, correct_speed = false), ε, 1.1ω)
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
    # the pole objective (gray and binary) and the detuning gradient, through the generic code
    o = PoleObjective(c)
    gp = zeros(length(p0))
    o(p0, gp)
    @test check_gradient(p -> o(p, zeros(length(p))), gp, p0; rng, h = 1e-6, rtol = 1e-5)
    o(p0, zeros(length(p0)))       # the stiff direction at p0 (the check above moved o)
    dδ = copy(o.stiff[1])
    @test check_gradient(p -> (o(p, zeros(length(p))); real(o.pole)), dδ, p0; rng, h = 1e-6, rtol = 1e-5)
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
