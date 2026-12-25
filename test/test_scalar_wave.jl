# ScalarWave physics (TE, acoustics): the design enters the stiffness K(ε) and the mass.

ω = 2π
@testset "$name ($(D)D)" for D in (1, 2),
    (name, make, εmax) in (
        ("TE", (g; kw...) -> TEHelmholtz(g; ω_pml = ω, kw...), 6.0),
        ("acoustic", (g; kw...) -> AcousticHelmholtz(g; ω_pml = ω, ρ_solid = 3.0, κ_solid = 0.5, kw...), 2.0),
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
    @test stiffness(make(g; correct_wave_speed = false), ones(ComplexF64, n)) ≈ laplacian(g, ω)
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
    a, m = (e -> one(e), e -> zero(e)), (e -> e, e -> one(e))
    P = ScalarWave(g; ω_pml = ω, coefficient = a, mass = m, correct_wave_speed = false)
    ε = ComplexF64.(1 .+ 5rand(MersenneTwister(3), length(g)))
    @test system_matrix(P, ε, 1.1ω) ≈ system_matrix(ScalarHelmholtz(g; ω_pml = ω, correct_wave_speed = false), ε, 1.1ω)
end

@testset "design whose field crosses surfaces: $name ($(D)D)" for D in 1:3,
    (name, ε_max, make) in (
        ("H_z", 6 + 1e-3im, (g, c) -> TEHelmholtz(g; ω_pml = ω, correct_wave_speed = c)),
        (
            "acoustic",
            2 + 1e-3im,
            (g, c) -> AcousticHelmholtz(g; ω_pml = ω, ρ_solid = 3.0, κ_solid = 0.5, correct_wave_speed = c),
        ),
    ),
    projection in (NoProjection(), TanhProjection(8.0), SubpixelProjection(8.0), SubpixelProjection(Inf))

    g = Grid(ntuple(_ -> 0.8, D); resolution = 8, dpml = 0.3)
    d = DesignRegion(g, box_mask(g, 0.6); ε_max, filter_radius = 0.2, projection)
    p = rand(MersenneTwister(1), length(d))
    for correct_wave_speed in (true, false)
        P = make(g, correct_wave_speed)
        θ = material(P, d, p)
        w = randn(MersenneTwister(2), ComplexF64, length(θ))
        gp = material_vjp(P, d, p, w)
        @test check_gradient(x -> real(sum(w .* material(P, d, x))), gp, p; rng = MersenneTwister(3))
        @test norm(stiffness(P, θ) - transpose(stiffness(P, θ))) <= 1e-12 * norm(stiffness(P, θ))
    end
end

@testset "H_z against exact modes" begin
    # H_z ∝ J_m(√ε ω₀ r) cos mθ inside the disc, H_m outside, H_z and ∂ᵣH_z/ε continuous (ε = 6)
    function modes(x₀, res, use_design)
        a = real(x₀) / ω
        g = Grid((2a + 1, 2a + 1); resolution = res, dpml = 1.0)
        side = 2a + 0.4
        d = DesignRegion(g, box_mask(g, side); ε_max = 6, projection = SubpixelProjection(Inf))
        r = [hypot((x .- center(g))...) for x in Iterators.product(coordinates(g)...)][d.indices]
        p = clamp.(0.5 .+ 2 .* (a .- r), 0, 1)
        P = TEHelmholtz(g; ω_pml = ω)
        ε = use_design ? material(P, d, p) : permittivity(d, p)
        resonance(P, ε, x₀ / a).ω / (x₀ / a)
    end
    linewidth_error(x₀, z) = imag(z * x₀) / imag(x₀) - 1
    for x₀ in (3.401236014241 - 0.02000689969523im, 3.896189118551 - 0.00811980412675im)
        z = modes(x₀, 30, true)
        @test abs(real(z) - 1) < 0.005
        @test abs(linewidth_error(x₀, z)) < 0.06
        @test abs(linewidth_error(x₀, modes(x₀, 30, false))) > 0.12     # the mean of 1/ε in every direction
    end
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
    o(p0, zeros(length(p0)))       # back to p0 (the check above moved o)
    dδ = detuning_gradient(o)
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

@testset "setting up a fine grid takes memory in proportion to its nodes" begin
    memory(r) = @allocated TEHelmholtz(Grid((1.0, 1.0); resolution = r); ω_pml = 2π)
    memory(10)      # compile
    @test memory(60) < 6memory(30)      # four times the nodes; it was 16 times the memory
end
