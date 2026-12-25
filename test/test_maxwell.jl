# Full-vector 3D Maxwell (Yee grid, UPML): structure, physics and gradients.

@testset "Maxwell3D structure" begin
    rng = MersenneTwister(21)
    g = Grid((0.6, 0.5, 0.4); resolution = 6, dpml = 0.3)
    P = Maxwell3D(g; ω_pml = 2π, correct_wave_speed = false)
    nx, ny, nz = g.n
    N, n = parameter_length(P), system_size(P)
    @test N == length(g)
    @test n == (nx + 1) * ny * nz + nx * (ny + 1) * nz + nx * ny * (nz + 1)
    ε = ComplexF64.(1 .+ 5rand(rng, N)) .+ 0.01im
    K, M = stiffness(P, ε), mass(P, ε)
    @test norm(K - transpose(K)) <= 1e-12 * norm(K)
    @test M == transpose(M)
    @test M ≈ Diagonal(P.Λ .* (P.average * ε))                # an array ε: the plain Yee scheme
    @test system_matrix(P, ε, 2π) ≈ K - (2π)^2 * M
    # one sparsity pattern for every design (symbolic factorizations are reused)
    A1, A2 = system_matrix(P, ones(N), 2π), system_matrix(P, ε, 2π)
    @test A1.colptr == A2.colptr && A1.rowval == A2.rowval
    # ∇×∇φ = 0 exactly on the Yee grid, through the PML (the curl is unstretched): the
    # discrete gradient of any node field lies in the null space of K
    D(a) = Uriel.Waves._yee_axis(g, a, 2π).D
    I_(a) = sparse(1.0I, g.n[a], g.n[a])
    Gr = [
        Uriel.Waves._kron3(D(1), I_(2), I_(3))
        Uriel.Waves._kron3(I_(1), D(2), I_(3))
        Uriel.Waves._kron3(I_(1), I_(2), D(3))
    ]
    φ = randn(rng, ComplexF64, N)
    @test norm(K * (Gr * φ)) <= 1e-10 * norm(K) * norm(Gr * φ)
    # the bilinear forms' ε-derivatives
    a, c, δ = randn(rng, ComplexF64, n), randn(rng, ComplexF64, n), randn(rng, ComplexF64, N)
    q(e) = transpose(a) * mass(P, e) * c
    h = 1e-6
    @test (q(ε .+ h .* δ) - q(ε .- h .* δ)) / 2h ≈ sum(mass_vjp(P, ε, a, c) .* δ) rtol = 1e-8
    @test all(iszero, stiffness_vjp(P, ε, a, c))
    # the dipole: unit total weight on the edges of its component only
    for axis in 1:3
        b = dipole_source(P, center(g), axis)
        @test sum(b) ≈ 1
        lo = axis == 1 ? 0 : axis == 2 ? (nx + 1) * ny * nz : (nx + 1) * ny * nz + nx * (ny + 1) * nz
        @test all(iszero, b[1:lo]) && sum(b[(lo + 1):end]) ≈ 1
    end
    @test_throws ArgumentError dipole_source(P, center(g), 4)
end

@testset "Maxwell3D vacuum dipole" begin
    # Im Gᵢᵢ(x, x) = ω/6π for ∇×∇×G − ω²G = δ in vacuum: the LDOS of a unit-weight dipole is
    # that times the cell volume (the weights stand for a δ of strength h³)
    g = Grid((1.0, 1.0, 1.0); resolution = 10, dpml = 0.5)
    ω = 2π
    P = Maxwell3D(g; ω_pml = ω)
    for axis in (1, 3)
        b = dipole_source(P, center(g), axis)
        L = vacuum_ldos(P, ω, b) / prod(g.h)
        @test L ≈ ω / 6π rtol = 0.05
    end
end

@testset "Maxwell3D gradients and resonances" begin
    rng = MersenneTwister(22)
    g = Grid((0.5, 0.5, 0.5); resolution = 6, dpml = 0.3)
    ω = 2π
    P = Maxwell3D(g; ω_pml = ω)
    N = parameter_length(P)
    ε = ComplexF64.(1 .+ 5rand(rng, N)) .+ 0.01im
    b = dipole_source(P, center(g), 3)
    L, gL, _, _ = ldos_gradient(P, ε, ω, b)
    @test L > 0
    @test check_gradient(e -> ldos(P, e, ω, b), gL, ε; rng)
    _, gω̂ = source_pole(P, ε, ω, b)
    for w in (1.0, 1.0im)
        @test check_gradient(e -> real(w * source_pole(P, e, ω, b)[1]), w .* gω̂, ε; rng, h = 1e-6, rtol = 1e-4)
    end
    # without the near field of the source: at the window frequency, and in the pole
    near_field, ωc = 3.0, ω + 0.4im
    windowed(e, ω) = ldos_gradient(P, e, ω, b; near_field)
    L, gL, _, dW = windowed(ε, ωc)
    @test check_gradient(e -> windowed(e, ωc)[1], gL, ε; rng)
    @test dW ≈ (windowed(ε, ωc + 1e-4im)[1] - windowed(ε, ωc - 1e-4im)[1]) / 2e-4 rtol = 1e-5
    @test windowed(ε, ω)[1] ≈ ldos(P, ε, ω, b) rtol = 1e-10
    _, gω̂ = source_pole(P, ε, ω, b; near_field)
    for w in (1.0, 1.0im)
        pole(e) = real(w * source_pole(P, e, ω, b; near_field)[1])
        @test check_gradient(pole, w .* gω̂, ε; rng, h = 1e-6, rtol = 1e-4)
    end
    r = resonance(P, ε, ω)
    K, M = stiffness(P, ε), mass(P, ε)
    @test norm(K * r.u - r.ω^2 * (M * r.u)) <= 1e-6 * norm(K * r.u)
    @test abs(r.ω) > 1      # a physical mode, not the static null space
    # the pole objective through a design region
    d = DesignRegion(g, box_mask(g, (0.3, 0.3, 0.3)); ε_max = 6 + 1e-3im, filter_radius = 0.15)
    c = CavityProblem(P, d, b, ω)
    o = PoleObjective(c)
    p = 0.3 .+ 0.4rand(rng, length(d))
    gp = zeros(length(p))
    o(p, gp)
    @test check_gradient(z -> o(z, zeros(length(z))), gp, p; rng, h = 1e-6, rtol = 1e-4)
end

@testset "Maxwell3D material of a design" begin
    g = Grid((0.6, 0.6, 0.6); resolution = 8, dpml = 0.3)
    P = Maxwell3D(g; ω_pml = 2π)
    n = system_size(P)
    region(projection; filter_radius = 0.2) =
        DesignRegion(g, box_mask(g, (0.4, 0.4, 0.4)); ε_max = 6 + 1e-3im, filter_radius, projection)
    p = rand(MersenneTwister(1), length(region(NoProjection())))
    projections = (NoProjection(), TanhProjection(8.0), SubpixelProjection(8.0), SubpixelProjection(Inf))
    for projection in projections, P in (P, Maxwell3D(g; ω_pml = 2π, correct_wave_speed = false))
        d = region(projection)
        θ, w = material(P, d, p), randn(MersenneTwister(2), ComplexF64, n + 3length(g))
        @test check_gradient(
            x -> real(sum(w .* material(P, d, x))),
            material_vjp(P, d, p, w),
            p;
            rng = MersenneTwister(3),
        )
        M = mass(P, θ)
        @test M ≈ transpose(M) rtol = 1e-14
        @test iszero(θ[(n + 1):end]) == !(projection isa SubpixelProjection)
    end
    # a flat surface normal to x: E_x sees 1/⟨1/ε⟩ there, E_y and E_z see ⟨ε⟩, and nothing couples them
    d = region(SubpixelProjection(Inf); filter_radius = 0)
    x = coordinates(g)[1][[I[1] for I in CartesianIndices(size(g))[d.indices]]]
    m = surface_average(d, clamp.(0.5 .+ (0.31 .- x), 0, 1), P.average, (identity, one))
    ε, T, off = m[1:n], m[(n + 1):(2n)], m[(2n + 1):end]
    F = (ε .- 1) ./ (d.ε_max - 1)
    cut = findall(>(1e-6), abs.(T))
    @test !isempty(cut) && all(<=((g.n[1] + 1) * g.n[2] * g.n[3]), cut)
    @test (ε .- T)[cut] ≈ (1 ./ (1 .- F .+ F ./ d.ε_max))[cut]
    @test norm(off) < 1e-12
end

@testset "Maxwell3D against the exact sphere" begin
    # The TM₃ mode (m = 0, Q = 14) of a sphere with ε = 6: E = ∇×∇×(r f(kr) P₃(cos θ))/ε, f = j₃ inside and h₃ outside.
    # Its field crosses the surface. A dipole's LDOS would mix in how the grid spreads the source.
    up(l, f₀, f₁, z) = l == 0 ? f₀(z) : l == 1 ? f₁(z) : (2l - 1) / z * up(l - 1, f₀, f₁, z) - up(l - 2, f₀, f₁, z)
    j(z) = up(3, z -> sin(z) / z, z -> sin(z) / z^2 - cos(z) / z, z)
    h(z) = up(3, z -> -im * cis(z) / z, z -> cis(z) * (-1 / z - im / z^2), z)
    D(f, z) = ((z + 1e-6) * f(z + 1e-6) - (z - 1e-6) * f(z - 1e-6)) / 2e-6      # (z f)′
    ω, x₀ = 2π, 2.594931090335283 - 0.09109644845193424im                       # x₀ = ω₀ a
    @test abs(D(j, sqrt(6) * x₀) / 6j(sqrt(6) * x₀) - D(h, x₀) / h(x₀)) < 1e-6      # it is a mode
    function field(q, a, ω₀)
        r, ρ = norm(q), hypot(q[1], q[2])
        c, s = q[3] / r, ρ / r
        inside = r < a
        f, k, ε = inside ? (j, sqrt(6) * ω₀, 6) : (h, ω₀, 1)
        amplitude = 1 / (f(k * a) * ε)
        Er, Eθ = 12f(k * r) / r * (5c^3 - 3c) / 2, D(f, k * r) / r * -s * (15c^2 - 3) / 2
        amplitude .* (Er .* q ./ r .+ Eθ .* (c * q[1] / max(ρ, 1e-9), c * q[2] / max(ρ, 1e-9), -s))
    end
    function frequency_error(a, correct_wave_speed)
        g = Grid(ntuple(_ -> 2a + 0.6, 3); resolution = 12, dpml = 0.5)
        P = Maxwell3D(g; ω_pml = ω, correct_wave_speed)
        side, symmetry = ntuple(_ -> 2a + 0.3, 3), (:mirror_x, :mirror_y, :mirror_z)
        d = DesignRegion(g, box_mask(g, side); ε_max = 6, projection = SubpixelProjection(Inf), symmetry)
        r = [hypot((x .- center(g))...) for x in Iterators.product(coordinates(g)...)][d.indices]
        p = (d.S' * clamp.(0.5 .+ 2 .* (a .- r), 0, 1)) ./ vec(sum(d.S; dims = 1))
        R, ω₀ = CavityProblem(P, d, dipole_source(P, center(g), 3), ω).physics, x₀ / a
        # Rayleigh quotient iteration from the exact field, zero in the PML: stays on that mode
        u = ComplexF64[]
        for c in 1:3, I in CartesianIndices(ntuple(t -> g.n[t] + (t == c), 3))
            q = ntuple(t -> (I[t] - (t == c) / 2) * g.h[t] - g.L[t] / 2 - g.dpml, 3)
            push!(u, maximum(abs, q) > g.L[1] / 2 ? 0 : field(q, a, ω₀)[c])
        end
        u, ε, λ = R.P' * u ./ R.multiplicity, material(P, d, p), ω₀^2
        K, M = stiffness(R, ε), mass(R, ε)
        for _ in 1:4
            u = normalize(lu(K - λ * M) \ (M * u))
            λ = (transpose(u) * K * u) / (transpose(u) * M * u)
        end
        real(sqrt(λ)) / real(ω₀) - 1
    end
    for a in (0.405, 0.421)
        @test abs(frequency_error(a, true)) < 0.015
        # without the wave-speed correction, waves are too slow. The mean of ε in every direction gives −6 %
        @test -0.03 < frequency_error(a, false) < -0.02
    end
end

@testset "Maxwell3D mirror symmetry" begin
    rng = MersenneTwister(23)
    g = Grid((0.6, 0.6, 0.6); resolution = 6, dpml = 0.3)
    ω = 2π
    P = Maxwell3D(g; ω_pml = ω)
    sym = (:mirror_x, :mirror_y, :mirror_z)
    d = DesignRegion(g, box_mask(g, (0.4, 0.4, 0.4)); ε_max = 6 + 1e-3im, filter_radius = 0.15, symmetry = sym)
    p = 0.3 .+ 0.4rand(rng, length(d))
    ε = material(P, d, p)
    for axis in 1:3
        b = dipole_source(P, center(g), axis)
        c = CavityProblem(P, d, b, ω)
        cf = CavityProblem(P, d, b, ω; symmetry_reduction = false)
        @test c.physics isa SymmetryReduced && !(cf.physics isa SymmetryReduced)
        @test 7 < system_size(cf.physics) / system_size(c.physics) < 9
        @test norm(c.physics.K - transpose(c.physics.K)) <= 1e-12 * norm(c.physics.K)
        @test c.ldos_scale ≈ cf.ldos_scale rtol = 1e-9
        @test ldos(c.physics, ε, ω, c.source) ≈ ldos(cf.physics, ε, ω, cf.source) rtol = 1e-9
        o, of = PoleObjective(c), PoleObjective(cf)
        g1, g2 = zeros(length(p)), zeros(length(p))
        @test o(p, g1) ≈ of(p, g2) rtol = 1e-8
        @test g1 ≈ g2 rtol = 1e-6
        @test o.pole ≈ of.pole rtol = 1e-10
    end
    # an off-centre source with no symmetry left: the full grid is kept
    b = dipole_source(P, center(g) .+ (0.1, 0.1, 0.1), 3)
    @test !(@test_logs (:info, r"shares none") match_mode = :any CavityProblem(P, d, b, ω).physics isa SymmetryReduced)
end
