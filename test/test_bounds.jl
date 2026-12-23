# Upper bounds on the LDOS: they must hold for every design we can produce, and the dual
# machinery (gradient, Hessian) must be exact.

ω = 2π
gb = Grid(3.0; resolution = 20)
mk(εmax) = CavityProblem(gb, DesignRegion(gb, box_mask(gb, 2.0); ε_max = εmax), point_source(gb, center(gb)), ω)

@testset "bound ≥ every design ($(imag(εmax) > 0 ? "lossy" : "lossless"), Q_bw = $Qbw)" for εmax in
                                                                                            (12.0 + 0im, 12 + 0.01im),
    Qbw in (10.0, 1000.0, Inf)

    c = mk(εmax)
    d = c.design
    B, info = ldos_bound(c; q_bandwidth = Qbw)
    if !isfinite(Qbw) && imag(εmax) == 0
        @test B == Inf                                # lossless + single frequency: unbounded
        continue
    end
    @test info.converged
    val(p) =
        (
            isfinite(Qbw) ? averaged_ldos(c.physics, permittivity(d, p), ω, c.source; q_bandwidth = Qbw) :
            ldos(c.physics, permittivity(d, p), ω, c.source)
        ) / c.ldos_scale
    designs = [zeros(length(d)), ones(length(d)), [rand(MersenneTwister(s), length(d)) for s in 1:20]...]
    @test all(p -> val(p) <= B, designs)
    r = optimize_gray(c, fill(0.5, length(d)); maxeval = 150)     # an optimized design
    @test val(r.p) <= B
end

@testset "more clusters never loosen the bound" begin
    c = mk(12.0 + 0im)
    B1, _ = ldos_bound(c; q_bandwidth = 100, clusters = 1)
    B4, i4 = ldos_bound(c; q_bandwidth = 100, clusters = 4)
    @test i4.clusters == 4
    @test B4 <= B1 * (1 + 1e-10)
end

@testset "dual gradient and Hessian" begin
    c = mk(12 + 0.01im)
    d = c.design
    ω̃ = complex_frequency(ω, 50)
    ε₀ = copy(d.ε_background)
    ε₀[d.indices] .= d.ε_min
    F = lu(system_matrix(c.physics, ε₀, ω̃))
    e = F \ c.source
    w = (F \ conj.(c.source))[d.indices]
    nd = length(d.indices)
    G = Uriel.Bounds._design_green(F, sparse(1:nd, d.indices, ones(nd), nd, length(c.source)), sparse(1.0I, nd, nd))
    Δ = d.ε_max - d.ε_min
    U = (Δ * ω̃^2) .* G
    U[diagind(U)] .-= 1
    lin = conj(-1im * ω̃^2) .* conj.(w)
    blocks = Uriel.Bounds._cluster_blocks(d, 2)
    κ₀ = im * conj(Δ * ω̃^2) / abs(Δ * ω̃^2)
    x = [fill(real(κ₀), 2); fill(imag(κ₀), 2)] .* 3
    f, g, H, _ = Uriel.Bounds._dual(x, U, e[d.indices], Δ, lin, blocks)
    fx(y) = Uriel.Bounds._dual(y, U, e[d.indices], Δ, lin, blocks)[1]
    gx(y) = Uriel.Bounds._dual(y, U, e[d.indices], Δ, lin, blocks)[2]
    @test check_gradient(fx, g, x; rng = MersenneTwister(3), h = 1e-6, rtol = 1e-5)
    for j in 1:2, k in 1:4
        dx = zeros(4)
        dx[k] = 1e-6
        @test (gx(x .+ dx)[j] - gx(x .- dx)[j]) / 2e-6 ≈ H[j, k] rtol = 1e-4 atol = 1e-8 * maximum(abs, H)
    end
    @test isposdef(Symmetric(H) + 1e-12 * maximum(abs, H) * I)  # convex dual
    # the interior-point barrier −logdet(−H(κ)): gradient and Hessian
    ψ, gb, Hb = Uriel.Bounds._logdet_barrier(x, U, blocks)
    bx(y) = Uriel.Bounds._logdet_barrier(y, U, blocks)[1]
    @test check_gradient(bx, gb, x; rng = MersenneTwister(4), h = 1e-6, rtol = 1e-5)
    for k in 1:4
        dx = zeros(4)
        dx[k] = 1e-6
        fdk =
            (
                Uriel.Bounds._logdet_barrier(x .+ dx, U, blocks)[2] -
                Uriel.Bounds._logdet_barrier(x .- dx, U, blocks)[2]
            ) ./ 2e-6
        @test fdk ≈ Hb[:, k] rtol = 1e-4 atol = 1e-8 * maximum(abs, Hb)
    end
end

@testset "bound seed design" begin
    c = mk(12 + 0.01im)
    B, info = ldos_bound(c)
    @test length(info.design) == length(c.design)
    @test all(x -> 0 <= x <= 1, info.design)
    @test 0 < count(x -> x > 0.5, info.design) < length(c.design)   # a structure, not a uniform slab
    @test ldos(c.physics, permittivity(c.design, info.design), ω, c.source) / c.ldos_scale <= B
    _, info∞ = ldos_bound(mk(12.0 + 0im))                           # infinite bound: neutral start
    @test info∞.design == fill(0.5, length(c.design))
end

@testset "3D bound on the symmetry orbits" begin
    g = Grid((1.2, 1.2, 1.2); resolution = 6, dpml = 0.4)
    sym = (:mirror_x, :mirror_y, :mirror_z)
    d = DesignRegion(g, box_mask(g, (0.8, 0.8, 0.8)); ε_max = 6 + 0.01im, filter_radius = 0.2, symmetry = sym)
    c = CavityProblem(g, d, point_source(g, center(g)), 2π)
    @test c.physics isa SymmetryReduced
    Bs, info = ldos_bound(c; q_bandwidth = 100, symmetric = true)
    @test info.converged
    @test Bs ≈ ldos_bound(c; q_bandwidth = 100)[1] rtol = 1e-6
    # a valid bound: above the symmetric designs it suggests and a random one
    for p in (info.design, rand(MersenneTwister(4), length(d)))
        ε = permittivity(d, p)
        @test averaged_ldos(c.physics, ε, 2π, c.source; q_bandwidth = 100) / c.ldos_scale <= Bs
    end
end
