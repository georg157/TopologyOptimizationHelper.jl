# Grids with a fine box: coarser cells in the air and the PML must change neither the design nor, beyond the grid error, the result

ω = 2π

@testset "nodes in $(D)D" for D in 1:3
    L = ntuple(_ -> 1.6, D)
    even, uneven = Grid(L; resolution = 13), Grid(L; resolution = 13, fine_box = 1.0)
    @test all(size(uneven) .< size(even))
    @test all(center(uneven) .≈ center(even))
    x, h = coordinates(uneven)[1], even.h[1]
    @test x .+ reverse(x) ≈ fill(1.6, length(x))
    @test all(h * (1 - 1e-9) .<= diff(x) .<= 2h)
    @test sum(Uriel.Grids._volume_factor(uneven)) * prod(uneven.h) ≈ (2.6 - (x[1] + 0.5))^D       # half the last link belongs to the wall
    # the design has the same nodes, orbits and filter
    d, e = map((uneven, even)) do g
        DesignRegion(g, box_mask(g, 0.95); filter_radius = 0.2, symmetry = :mirror_x)
    end
    @test coordinates(uneven)[1][findall(vec(any(reshape(d.mask, size(uneven)[1], :); dims = 2)))] ≈
          coordinates(even)[1][findall(vec(any(reshape(e.mask, size(even)[1], :); dims = 2)))]
    @test d.S == e.S && d.W == e.W
end

@testset "wrong input" begin
    @test_throws ArgumentError Grid(1.6; fine_box = 2.0)
    @test_throws ArgumentError Grid(1.6; fine_box = 1.0, coarsening = 0.5)
    @test_throws DimensionMismatch Grid((1.6, 1.6); fine_box = (1.0, 1.0, 1.0))
    g = Grid((1.6, 1.6); resolution = 12, fine_box = 0.8)
    @test_throws ArgumentError DesignRegion(g, box_mask(g, 1.2))
    @test_throws ArgumentError Elasticity2D(g; ω_pml = ω, modulus = (1, 2), density = (1, 2))
end

# the same wave equation and source on both grids
waves = (
    ("E_z", 2, 30, ScalarHelmholtz, (g, P, p) -> point_source(g, p)),
    ("H_z", 2, 30, TEHelmholtz, (g, P, p) -> point_source(g, p)),
    ("scalar 3D", 3, 8, ScalarHelmholtz, (g, P, p) -> point_source(g, p)),
    ("Maxwell", 3, 8, Maxwell3D, (g, P, p) -> dipole_source(P, p, 3)),
)
@testset "$name" for (name, D, resolution, make, source) in waves
    L = ntuple(_ -> 1.2, D)
    even, uneven = Grid(L; resolution), Grid(L; resolution, fine_box = 0.6)
    mirrors = (:mirror_x, :mirror_y, :mirror_z)[1:D]
    function setup(g)
        P = make(g; ω_pml = ω)
        d = DesignRegion(
            g,
            box_mask(g, 0.55);
            ε_max = 6 + 1e-3im,
            filter_radius = 0.2,
            projection = SubpixelProjection(Inf),
            symmetry = mirrors,
        )
        P, d
    end
    (P, d), (Pe, de) = setup(uneven), setup(even)
    @test length(d) == length(de)
    p = rand(MersenneTwister(1), length(d))
    A = system_matrix(P, material(P, d, p), ω)
    @test norm(A - transpose(A)) < 1e-14 * norm(A)
    # empty space, with the source in the fine box, in the coarse air and between two nodes
    for shift in (0.0, 0.51, 0.373)
        point = center(uneven) .+ ntuple(a -> a == 1 ? shift : 0.0, D)
        @test vacuum_ldos(P, ω, source(uneven, P, point)) ≈ vacuum_ldos(Pe, ω, source(even, Pe, point)) rtol =
            D == 2 ? 0.02 : 0.05
    end
    # a design
    b, be = source(uneven, P, center(uneven)), source(even, Pe, center(even))
    @test ldos(P, material(P, d, p), ω, b) / vacuum_ldos(P, ω, b) ≈
          ldos(Pe, material(Pe, de, p), ω, be) / vacuum_ldos(Pe, ω, be) rtol = (D == 2 ? 0.02 : 0.08)     # shrinks with the grid error: 5% here, 0.6% at resolution 16
    # symmetries of the field, and the gradient through the whole objective
    c, full = CavityProblem(P, d, b, ω), CavityProblem(P, d, b, ω; symmetry_reduction = false)
    @test c.physics isa SymmetryReduced && system_size(c.physics) < system_size(P) / 2^D * 1.5
    g, gf = zeros(length(d)), zeros(length(d))
    @test PoleObjective(c)(p, g) ≈ PoleObjective(full)(p, gf) rtol = 1e-8
    @test g ≈ gf rtol = 1e-6
    o = PoleObjective(c)
    @test check_gradient(x -> o(x, zeros(length(x))), g, p; rtol = 1e-4)
end

@testset "an optimized design keeps its resonance on the even grid" begin
    problems = map((1.0, nothing)) do fine_box
        g = Grid((1.6, 1.6); resolution = 30, fine_box)
        d = DesignRegion(
            g,
            box_mask(g, 1.0);
            ε_max = 6,
            filter_radius = 0.15,
            projection = TanhProjection(8.0),
            symmetry = (:mirror_x, :mirror_y),
        )
        CavityProblem(g, d, point_source(g, center(g)), ω)
    end
    result = optimize_binary(problems[1], fill(0.5, length(problems[1].design)); maxeval = 100)
    @test result.value > 10
    c = problems[2]
    d = Uriel.Design.with_projection(c.design, SubpixelProjection(Inf))
    pole = source_pole(c.physics, material(c.physics, d, result.p), ω, c.source)[1]
    @test real(pole) ≈ ω rtol = 1e-3
    @test -real(pole) / 2imag(pole) ≈ result.Q rtol = 0.03
end
