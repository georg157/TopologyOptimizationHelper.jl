# Plane-stress elasticity: vector unknowns, design in both K and M.

@testset "Elasticity2D" begin
    rng = MersenneTwister(11)
    g = Grid((1.2, 1.0); resolution = 8, dpml = 0.3)
    ωm = 2.0                                             # c_s ≈ 0.62, λ_s ≈ 2
    P = Elasticity2D(g; ω_pml = ωm, modulus = (e -> e^3, e -> 3e^2), density = (e -> e, e -> one(e)))
    N, n = parameter_length(P), system_size(P)
    @test n == 2N
    # the system matrix keeps one sparsity pattern for every design: a uniform material makes
    # neighbouring element contributions cancel exactly, and those zeros must stay stored
    A1, A2 = system_matrix(P, ones(N), ωm), system_matrix(P, 0.2 .+ 0.8rand(MersenneTwister(1), N), ωm)
    @test A1.colptr == A2.colptr && A1.rowval == A2.rowval
    ε = ComplexF64.(0.2 .+ 0.8rand(rng, N)) .+ 0.01im
    K, M = stiffness(P, ε), mass(P, ε)
    @test norm(K - transpose(K)) <= 1e-12 * norm(K)
    @test norm(M - transpose(M)) == 0
    # rigid translations carry no strain, even through the PML
    for d in 1:2
        t = zeros(ComplexF64, n)
        t[d:2:end] .= 1
        @test norm(K * t) <= 1e-10 * norm(K) * norm(t)
    end
    a, c, δ = randn(rng, ComplexF64, n), randn(rng, ComplexF64, n), randn(rng, ComplexF64, N)
    h = 1e-6
    for (op, vjp) in ((stiffness, stiffness_vjp), (mass, mass_vjp))
        q(ε) = transpose(a) * op(P, ε) * c
        @test (q(ε .+ h .* δ) - q(ε .- h .* δ)) / 2h ≈ sum(vjp(P, ε, a, c) .* δ) rtol = 1e-6
    end
    b = point_force(g, center(g), (0.0, 1.0))
    L, gL, _, _ = ldos_gradient(P, ε, ωm, b)
    @test L > 0                                          # a force does work on the medium
    @test check_gradient(e -> ldos(P, e, ωm, b), gL, ε; rng)
    r = resonance(P, ε, ωm)
    @test norm(K * r.u - r.ω^2 * (M * r.u)) <= 1e-6 * norm(K * r.u)
    # the Padé source pole is holomorphic in ε: Re(w δω̂) checks real and imaginary parts
    _, gω̂, _ = source_pole(P, ε, ωm, b)
    for w in (1.0, 1.0im)
        @test check_gradient(e -> real(w * source_pole(P, e, ωm, b)[1]), w .* gω̂, ε; rng, h = 1e-7, rtol = 1e-5)
    end
end

@testset "mechanical cavity end to end" begin
    rng = MersenneTwister(12)
    g = Grid((1.2, 1.0); resolution = 8, dpml = 0.3)
    ωm = 2.0
    P = Elasticity2D(g; ω_pml = ωm, modulus = (e -> e^3, e -> 3e^2), density = (e -> e, e -> one(e)))
    d = DesignRegion(
        g,
        box_mask(g, (0.8, 0.6));
        ε_background = 1.0,
        ε_min = 0.05,
        ε_max = 1.0 + 0.01im,
        filter_radius = 0.2,
    )
    c = CavityProblem(P, d, point_force(g, center(g), (1.0, 0.0)), ωm)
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

@testset "point force in a homogeneous plane: exact radiated power" begin
    # Im G_xx(0) = (1/c_p² + 1/c_s²)/8ρ in 2D (independent of ω); plane stress, E = ρ = 1
    ν = 0.3
    exact = ((1 - ν^2) + 2(1 + ν)) / 8
    g = Grid((3.0, 3.0); resolution = 15, dpml = 1.0)
    ωm = 2π * 0.62
    P = Elasticity2D(g; ω_pml = ωm, ν, modulus = (e -> e, e -> one(e)), density = (e -> e, e -> one(e)))
    for dir in ((1.0, 0.0), (0.0, 1.0))
        @test ldos(P, ones(ComplexF64, length(g)), ωm, point_force(g, center(g), dir)) ≈ exact rtol = 0.03
    end
end
