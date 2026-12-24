# Grids in coordinates of the user's choice, against exact answers, the presets and a square grid

ω = 2π
vacuum_error(P, b, exact) = abs(vacuum_ldos(P, ω, b) / prod(P.grid.h) / exact - 1)
ellipse(resolution; L = 1.4) = Grid(
    (u, v) -> (0.5cosh(u) * cos(v), 0.5sinh(u) * sin(v)),
    (L, 2π);
    edges = (:center, :periodic),
    center = (0, π / 2),
    resolution,
)
grade(x) = sinh(1.5(x - 0.3)) / 1.5                    # small steps in the middle, larger ones outside
graded_box(resolution) = Grid((x, y, z) -> (grade(x), y, grade(z)), (0.6, 0.6, 0.6); resolution, dpml = 0.35)
parabolic(resolution) = Grid((s, t) -> (((t + 1)^2 - (s + 1)^2) / 2, (s + 1) * (t + 1)), (0.8, 0.8); resolution)

@testset "a map gives the preset" begin
    for (preset, custom, point) in (
        (
            PolarGrid(0.8; resolution = 12, rotations = 5),
            Grid(
                (r, φ) -> (r * cos(φ), r * sin(φ)),
                (0.8, 2π);
                edges = (:center, :periodic),
                resolution = 12,
                rotations = 5,
            ),
            (0.3, 0.4),
        ),
        (Grid((1.0, 0.8); resolution = 12), Grid((x, y) -> (x, y), (1.0, 0.8); resolution = 12), (0.3, 0.4)),
    )
        @test size(custom) == size(preset) && pml_distance(custom) ≈ pml_distance(preset)
        Ps = [TEHelmholtz(g; ω_pml = ω) for g in (preset, custom)]
        ε = 1 .+ rand(MersenneTwister(1), length(preset)) .+ 0im
        @test stiffness(Ps[1], ε) ≈ stiffness(Ps[2], ε) rtol = 1e-9
        @test point_source(preset, point) ≈ point_source(custom, point)
    end
    g, custom = (Grid(args..., (0.5, 0.4, 0.5); resolution = 8, dpml = 0.3) for args in ((), ((x, y, z) -> (x, y, z),)))
    ε = 1 .+ rand(MersenneTwister(1), length(g)) .+ 0im
    Ps = [Maxwell3D(grid; ω_pml = ω) for grid in (g, custom)]
    @test stiffness(Ps[1], ε) ≈ stiffness(Ps[2], ε) rtol = 1e-9
    @test mass(Ps[1], ε) ≈ mass(Ps[2], ε) rtol = 1e-9
end

@testset "vacuum LDOS" begin
    P = ScalarHelmholtz(Grid(x -> (sinh(x),), (1.0,); resolution = 40); ω_pml = ω)
    @test vacuum_error(P, point_source(P.grid, 0.4), 1 / 2ω) < 0.01
    P = ScalarHelmholtz(ellipse(20); ω_pml = ω)
    for point in ((0.0, π / 2), (0.1, 1.0), (0.7, 3.0))              # the first lies between the foci
        @test vacuum_error(P, point_source(P.grid, point), 1 / 4) < 0.01
    end
    P = ScalarHelmholtz(parabolic(25); ω_pml = ω)
    @test vacuum_error(P, point_source(P.grid, center(P.grid)), 1 / 4) < 0.02
    g = graded_box(10)
    P = Maxwell3D(g; ω_pml = ω)
    for axis in 1:2
        @test vacuum_error(P, dipole_source(P, center(g), axis), ω / 6π) < 0.05
    end
end

@testset "a design across the foci matches a square grid: $make" for make in (ScalarHelmholtz, TEHelmholtz)
    function enhancement(g, point)
        P, b = make(g; ω_pml = ω), point_source(g, point)
        d = DesignRegion(g, ball_mask(g, 0.75); ε_max = 6 + 0im, filter_radius = 0.3)
        c = g.position(center(g))
        inside(x) = ((x[1] - c[1]) / 0.62)^2 + ((x[2] - c[2]) / 0.45)^2 < 1
        ldos(P, material(P, d, Float64.(inside.(Uriel.Grids._positions(g)[d.indices]))), ω, b) / vacuum_ldos(P, ω, b)
    end
    square = enhancement(Grid((2.4, 2.4); resolution = 32), (1.2, 1.35))
    @test enhancement(ellipse(32), (asinh(0.3), π / 2)) ≈ square rtol = 0.02
end

@testset "gradients: $(nameof(make))" for make in (ScalarHelmholtz, TEHelmholtz, Maxwell3D),
    projection in (TanhProjection(8.0), SubpixelProjection(Inf))

    if make === Maxwell3D
        g = graded_box(8)
        P = make(g; ω_pml = ω)
        b = dipole_source(P, center(g), 2)
    else
        g = ellipse(10; L = 1.0)
        P = make(g; ω_pml = ω)
        b = point_source(g, (0.0, π / 2))
    end
    mask = ball_mask(g, make === Maxwell3D ? 0.24 : 0.6)
    symmetry = make === Maxwell3D ? (:mirror_y,) : (:mirror_x, :mirror_y)
    d = DesignRegion(g, mask; ε_max = 6 + 1e-3im, filter_radius = 0.2, projection, symmetry)
    p = rand(MersenneTwister(1), length(d))
    θ = material(P, d, p)
    K = stiffness(P, θ)
    @test norm(K - transpose(K)) < 1e-14 * norm(K)
    w = randn(MersenneTwister(2), ComplexF64, length(θ))
    @test check_gradient(x -> real(sum(w .* material(P, d, x))), material_vjp(P, d, p, w), p)
    gL = ldos_gradient(P, θ, ω, b)[2]
    @test check_gradient(x -> ldos(P, material(P, d, x), ω, b), material_vjp(P, d, p, gL), p; rtol = 1e-4)
end

@testset "optimization on elliptic coordinates" begin
    g = ellipse(12; L = 1.4)
    P, b = ScalarHelmholtz(g; ω_pml = ω), point_source(g, (0.0, π / 2))
    d = DesignRegion(
        g,
        ball_mask(g, 0.6; center = (0.0, π / 2));
        ε_max = 12,
        filter_radius = 0.1,
        symmetry = (:mirror_x, :mirror_y),
    )
    result = optimize_binary(CavityProblem(P, d, b, ω), fill(0.5, length(d)); maxeval = 200)
    @test result.value > 100
end

@testset "maps that cannot work are refused" begin
    @test_throws "right angles" Grid((x, y) -> (x + 0.3y, y), (1.0, 1.0))
    @test_throws "complex" Grid((x, y) -> (x + 0.01sin(real(x)), y), (1.0, 1.0))
    @test_throws "another node" Grid(
        (r, φ) -> ((r + 1) * cos(φ), (r + 1) * sin(φ)),
        (1.0, 2π);
        edges = (:center, :periodic),
    )
    @test_throws "edges" Grid((x, y) -> (x, y), (1.0, 1.0); edges = (:pml, :wall))
    @test_throws DimensionMismatch Grid((x, y) -> (x, y), (1.0, 1.0); edges = (:pml,))
    @test_throws "reflects" ScalarHelmholtz(ellipse(10); ω_pml = 0.8)
    @test_throws "every edge" Maxwell3D(
        Grid(
            (r, φ, z) -> (r * cos(φ), r * sin(φ), z),
            (0.5, 2π, 0.5);
            edges = (:center, :periodic, :pml),
            resolution = 6,
        );
        ω_pml = ω,
    )
end
