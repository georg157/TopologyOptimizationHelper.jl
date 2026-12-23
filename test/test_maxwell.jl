# Full-vector 3D Maxwell (Yee grid, UPML): structure, physics and gradients.

@testset "Maxwell3D structure" begin
    rng = MersenneTwister(21)
    g = Grid((0.6, 0.5, 0.4); resolution = 6, dpml = 0.3)
    P = Maxwell3D(g; ω_pml = 2π)
    nx, ny, nz = g.n
    N, n = parameter_length(P), system_size(P)
    @test N == length(g)
    @test n == (nx + 1) * ny * nz + nx * (ny + 1) * nz + nx * ny * (nz + 1)
    ε = ComplexF64.(1 .+ 5rand(rng, N)) .+ 0.01im
    K, M = stiffness(P, ε), mass(P, ε)
    @test norm(K - transpose(K)) <= 1e-12 * norm(K)
    @test M == transpose(M)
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
        L = vacuum_ldos(P, ω, b) / cell_volume(g)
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

@testset "Maxwell3D mirror symmetry" begin
    rng = MersenneTwister(23)
    g = Grid((0.6, 0.6, 0.6); resolution = 6, dpml = 0.3)
    ω = 2π
    P = Maxwell3D(g; ω_pml = ω)
    sym = (:mirror_x, :mirror_y, :mirror_z)
    d = DesignRegion(g, box_mask(g, (0.4, 0.4, 0.4)); ε_max = 6 + 1e-3im, filter_radius = 0.15, symmetry = sym)
    p = 0.3 .+ 0.4rand(rng, length(d))
    ε = permittivity(d, p)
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
    # an off-centre source has no parity: the full grid is kept
    b = dipole_source(P, center(g) .+ (0.1, 0.0, 0.0), 3)
    @test !(@test_logs (:info, r"no parity") match_mode = :any CavityProblem(P, d, b, ω).physics isa SymmetryReduced)
    @test_throws ArgumentError edge_symmetry_map(P, (:c4,), (1,))
end
