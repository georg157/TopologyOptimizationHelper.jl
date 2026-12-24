# Symmetry reduction must be exact: LDOS, resonances, gradients and optimization results of
# the reduced problem equal those of the full grid.

@testset "symmetry reduction ($sym)" for (sym, src) in (
    ((:mirror_x, :mirror_y), (0.0, 0.0)),
    ((:mirror_x,), (0.0, -0.6)),
    ((:c4,), (0.0, 0.0)),
)
    g = Grid((2.0, 2.0); resolution = 13)   # odd node count: the centre is a node
    d = DesignRegion(
        g,
        box_mask(g, (1.4, 1.4));
        ε_max = 6 + 0.01im,
        filter_radius = 0.15,
        projection = TanhProjection(4.0),
        symmetry = sym,
    )
    b = point_source(g, center(g) .+ src)
    ω = 2π
    cr = CavityProblem(g, d, b, ω)
    cf = CavityProblem(g, d, b, ω; symmetry_reduction = false)
    @test cr.physics isa SymmetryReduced
    @test cf.physics isa ScalarHelmholtz
    @test system_size(cr.physics) < system_size(cf.physics) / (length(sym) == 1 ? 1.9 : 3.5)   # orbits on the axes count once
    @test cr.ldos_scale ≈ cf.ldos_scale rtol = 1e-12
    p = 0.3 .+ 0.4rand(MersenneTwister(4), length(d))
    ε = vec(permittivity(d, p))
    @test ldos(cr.physics, ε, ω, cr.source) ≈ ldos(cf.physics, ε, ω, cf.source) rtol = 1e-10
    K = stiffness(cr.physics, ε)
    @test norm(K - transpose(K)) <= 1e-14 * norm(K)                       # still complex symmetric
    # the reduced resonance is a resonance of the full problem
    r = resonance(cr.physics, ε, ω; x0 = cr.source)
    u = expand_field(cr.physics, r.u)
    @test norm(cf.physics.K * u - r.ω^2 * (mass(cf.physics, ε) * u)) <= 1e-7 * norm(cf.physics.K * u)
    # the pole objective and its gradient agree between the reduced and the full problem
    gr, gf = zeros(length(p)), zeros(length(p))
    fr, ff = PoleObjective(cr)(p, gr), PoleObjective(cf)(p, gf)
    @test fr ≈ ff rtol = 1e-8
    @test gr ≈ gf rtol = 1e-6
    o = PoleObjective(cr)
    @test check_gradient(x -> o(x, zeros(length(x))), gr, p; rng = MersenneTwister(5), h = 1e-6, rtol = 1e-5)
    # result fields come back on the full grid; the bound delegates to the full grid
    res = optimize_gray(cr, p; maxeval = 20)
    @test length(res.resonance.u) == length(g)
    @test ldos_bound(cr; q_bandwidth = 30)[1] ≈ ldos_bound(cf; q_bandwidth = 30)[1] rtol = 1e-8
    # on the orbits (symmetric designs only): never looser, here equal (the full dual's
    # optimum is symmetric and interior); clusters tile a fundamental domain and tighten it
    Bf = ldos_bound(cf; q_bandwidth = 30)[1]
    Bs, info = ldos_bound(cr; q_bandwidth = 30, symmetric = true)
    @test Bs <= Bf * (1 + 1e-8)
    @test Bs ≈ Bf rtol = 1e-6
    @test length(info.design) == length(cr.design) && all(x -> 0 <= x <= 1, info.design)
    B2, info2 = ldos_bound(cr; q_bandwidth = 30, symmetric = true, clusters = 2)
    @test info2.clusters > 1 && B2 <= Bs * (1 + 1e-10)
end

@testset "no reduction when the source or background breaks the symmetry" begin
    g = Grid((2.0, 2.0); resolution = 13)   # odd node count: the centre is a node
    d = DesignRegion(g, box_mask(g, (1.4, 1.4)); symmetry = (:mirror_x, :mirror_y))
    @test CavityProblem(g, d, point_source(g, center(g) .+ (0.3, 0.2)), 2π).physics isa ScalarHelmholtz
    bg = ones(size(g))
    bg[1, :] .= 2                                                        # asymmetric background
    d2 = DesignRegion(g, box_mask(g, (1.4, 1.4)); ε_background = bg, symmetry = (:mirror_x,))
    @test CavityProblem(g, d2, point_source(g, center(g)), 2π).physics isa ScalarHelmholtz
end

@testset "a centred source on an even grid keeps the reduction" begin
    g = Grid((2.0, 2.0); resolution = 10)
    @test all(iseven, g.n)
    d = DesignRegion(g, box_mask(g, (1.4, 1.4)); symmetry = (:mirror_x, :mirror_y))
    b = point_source(g, center(g))
    cr, cf = CavityProblem(g, d, b, 2π), CavityProblem(g, d, b, 2π; symmetry_reduction = false)
    @test cr.physics isa SymmetryReduced
    ε = vec(permittivity(d, fill(0.5, length(d))))
    @test ldos(cr.physics, ε, 2π, cr.source) ≈ ldos(cf.physics, ε, 2π, cf.source) rtol = 1e-10
end

@testset "3D: three mirrors and c4 about z" begin
    g = Grid((1.0, 1.0, 1.0); resolution = 6, dpml = 0.4)
    @test_throws ArgumentError symmetry_map(Grid((1.0, 1.0)), trues(Grid((1.0, 1.0)).n), (:mirror_z,))
    for sym in ((:mirror_x, :mirror_y, :mirror_z), (:c4, :mirror_z))
        d = DesignRegion(g, box_mask(g, (0.8, 0.8, 0.8)); ε_max = 6 + 0.01im, filter_radius = 0.2, symmetry = sym)
        b = point_source(g, center(g))
        cr, cf = CavityProblem(g, d, b, 2π), CavityProblem(g, d, b, 2π; symmetry_reduction = false)
        @test cr.physics isa SymmetryReduced
        @test system_size(cr.physics) < system_size(cf.physics) / (sym[1] === :c4 ? 5 : 6)
        p = 0.3 .+ 0.4rand(MersenneTwister(7), length(d))
        gr, gf = zeros(length(p)), zeros(length(p))
        @test PoleObjective(cr)(p, gr) ≈ PoleObjective(cf)(p, gf) rtol = 1e-8
        @test gr ≈ gf rtol = 1e-6
    end
end

# Design in the stiffness (TE, acoustics) and vector fields (elasticity): the reduced problem
# equals the full one; the elastic force along y is odd under the y mirror (parity −1).
@testset "symmetry reduction of $name" for (name, mk, src, sym) in (
    ("TE", g -> TEHelmholtz(g; ω_pml = 2π), g -> point_source(g, center(g)), (:mirror_x, :mirror_y)),
    ("TE c4", g -> TEHelmholtz(g; ω_pml = 2π), g -> point_source(g, center(g)), (:c4,)),
    (
        "acoustic",
        g -> AcousticHelmholtz(g; ω_pml = 2π, ρ_solid = 6, κ_solid = 6),
        g -> point_source(g, center(g)),
        (:mirror_x, :mirror_y),
    ),
    (
        "elastic",
        g -> Elasticity2D(g; ω_pml = 2π, modulus = (e -> e^3, e -> 3e^2), density = (e -> e, e -> one(e))),
        g -> point_force(g, center(g), (0.0, 1.0)),
        (:mirror_x, :mirror_y),
    ),
    (
        "elastic c2",
        g -> Elasticity2D(g; ω_pml = 2π, modulus = (e -> e^3, e -> 3e^2), density = (e -> e, e -> one(e))),
        g -> point_force(g, center(g), (0.6, 0.8)),
        (:c2,),
    ),
)
    rng = MersenneTwister(31)
    g = Grid((1.6, 1.6); resolution = 10, dpml = 0.35)      # odd node count: centre node
    P = mk(g)
    εmin, εmax =
        name == "acoustic" ? (1.0, 1 / 6 + 1e-3im) :
        name in ("elastic", "elastic c2") ? (0.1, 1.0 + 0.01im) : (1.0, 6 + 0.01im)
    d = DesignRegion(g, box_mask(g, (1.0, 1.0)); ε_min = εmin, ε_max = εmax, filter_radius = 0.2, symmetry = sym)
    b = src(g)
    cr = CavityProblem(P, d, b, 2π)
    cf = CavityProblem(P, d, b, 2π; symmetry_reduction = false)
    @test cr.physics isa SymmetryReduced
    @test system_size(cr.physics) < system_size(cf.physics) / 1.9
    p = 0.3 .+ 0.4rand(rng, length(d))
    ε = permittivity(d, p)
    K = stiffness(cr.physics, ε)
    @test norm(K - transpose(K)) <= 1e-12 * norm(K)
    @test ldos(cr.physics, ε, 2π, cr.source) ≈ ldos(cf.physics, ε, 2π, cf.source) rtol = 1e-8
    o, of = PoleObjective(cr), PoleObjective(cf)
    g1, g2 = zeros(length(p)), zeros(length(p))
    @test o(p, g1) ≈ of(p, g2) rtol = 1e-8
    @test g1 ≈ g2 rtol = 1e-6
    @test check_gradient(x -> o(x, zeros(length(x))), g1, p; rng, h = 1e-6, rtol = 1e-4)
end

# A symmetry is a matrix, and the field keeps those products of the design's symmetries that the source shares.
# `fold`: how many times fewer unknowns, but for the few on an axis
@testset "symmetry as a matrix" begin
    wave(make) = g -> make(g; ω_pml = 2π)
    plate(g) = Elasticity2D(g; ω_pml = 2π, modulus = (e -> e^3, e -> 3e^2), density = (e -> e, e -> one(e)))
    centered(g, P) = point_source(g, center(g))
    disc(N) = PolarGrid(0.9; resolution = 10, rotations = N)
    square, cube = Grid((1.4, 1.4); resolution = 10, dpml = 0.35), Grid((1.0, 1.0, 1.0); resolution = 6, dpml = 0.4)
    diagonal = [0 1; 1 0]
    third = [0 0 1; 1 0 0; 0 1 0]                                                  # x → y → z → x
    dipole(axis) = (g, P) -> dipole_source(P, center(g), axis)
    for (name, g, make, source, symmetry, fold) in (
        ("3-fold", disc(3), wave(ScalarHelmholtz), centered, (:c3,), 3),
        ("5-fold", disc(5), wave(ScalarHelmholtz), centered, (:c5,), 5),
        ("8-fold and mirror", disc(8), wave(ScalarHelmholtz), centered, (:c8, :mirror_y), 16),
        ("H_z, 8-fold", disc(8), wave(TEHelmholtz), centered, (:c8,), 8),
        (
            "source off center on a mirror",
            disc(8),
            wave(ScalarHelmholtz),
            (g, P) -> point_source(g, (0.3, π / 2)),
            (:c8, :mirror_y),
            2,
        ),
        ("diagonal mirror", square, wave(ScalarHelmholtz), centered, (diagonal,), 1.8),
        (
            "force along y, c4 and mirror",
            square,
            plate,
            (g, P) -> point_force(g, center(g), (0.0, 1.0)),
            (:c4, :mirror_x),
            3.5,
        ),
        (
            "force along the diagonal, c4 and mirror",
            square,
            plate,
            (g, P) -> point_force(g, center(g), (1.0, 1.0)),
            (:c4, :mirror_x),
            3.5,
        ),
        ("Maxwell, dipole along z, c4", cube, wave(Maxwell3D), dipole(3), (:c4, :mirror_z), 7),
        ("Maxwell, dipole along x, c4", cube, wave(Maxwell3D), dipole(1), (:c4, :mirror_x, :mirror_z), 7),
        ("Maxwell, dipole along z, cubic", cube, wave(Maxwell3D), dipole(3), (:c4, :mirror_x, third), 14),
    )
        @testset "$name" begin
            P = make(g)
            b, elastic = source(g, P), P isa Elasticity2D
            d = DesignRegion(
                g,
                ball_mask(g, length(size(g)) == 3 ? 0.42 : 0.6);
                ε_min = elastic ? 0.1 : 1,
                ε_max = elastic ? 1 + 0.01im : 6 + 0.01im,
                filter_radius = 0.2,
                symmetry,
            )
            c, full = CavityProblem(P, d, b, 2π), CavityProblem(P, d, b, 2π; symmetry_reduction = false)
            @test c.physics isa SymmetryReduced
            @test system_size(c.physics) <= 1.01 * system_size(full.physics) / fold
            p = 0.3 .+ 0.4rand(MersenneTwister(8), length(d))
            ε = material(P, d, p)
            K = stiffness(c.physics, ε)
            @test norm(K - transpose(K)) <= 1e-12 * norm(K)
            @test ldos(c.physics, ε, 2π, c.source) ≈ ldos(P, ε, 2π, full.source) rtol = 1e-8
            g1, g2 = zeros(length(p)), zeros(length(p))
            objective = PoleObjective(c)
            @test objective(p, g1) ≈ PoleObjective(full)(p, g2) rtol = 1e-7
            @test g1 ≈ g2 rtol = 1e-6
            @test check_gradient(x -> objective(x, zeros(length(x))), g1, p; rtol = 1e-4)
        end
    end
    # what is not a symmetry of the grid or no symmetry at all
    for bad in (:c3, :mirror_z, :c0, :turn, [1 0; 1 1], [1 0 0; 0 1 0; 0 0 1])
        @test_throws ArgumentError DesignRegion(square, ball_mask(square, 0.6); symmetry = bad)
    end
end

@testset "bound with fewer symmetries in the field than in the design" begin
    g = Grid((1.4, 1.4); resolution = 10, dpml = 0.35)
    d = DesignRegion(g, box_mask(g, 0.8); ε_max = 6 + 0.01im, symmetry = (:c4, :mirror_x))
    c₀ = center(g)
    pair = point_source(g, c₀ .+ (0.25, 0)) - point_source(g, c₀ .- (0.25, 0))       # odd in x
    for b in (point_source(g, c₀ .+ (0.25, 0)), pair)
        c, full = CavityProblem(g, d, b, 2π), CavityProblem(g, d, b, 2π; symmetry_reduction = false)
        @test c.physics isa SymmetryReduced
        @test ldos_bound(c; q_bandwidth = 30, symmetric = true)[1] ≈ ldos_bound(full; q_bandwidth = 30)[1] rtol = 1e-4
    end
end
