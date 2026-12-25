# Circularly symmetric 3D structures on the (r, z) grid: exact answers, the full 3D solver, gradients, an optimization

ω = 2π
nodes(g) = vec(collect(Iterators.product(coordinates(g)...)))
grid = CylindricalGrid(0.6, 1.0; resolution = 10)
# a dipole at the center, along the axis (m = 0) or across it (m = 1), and what makes its raw LDOS the one in free space
dipole(g, m; kwargs...) = (P = Maxwell3D(g; ω_pml = ω, azimuthal_order = m, kwargs...);
(P, dipole_source(P, center(g), m == 0 ? 3 : 1)))
per_volume(g, m) = 1 / ((m == 0 ? 2π : π) * prod(g.h))
enhancement(P, ε, b) = ldos(P, ε, ω, b) / vacuum_ldos(P, ω, b)

@testset "grid" begin
    @test size(grid) == (11, 20) && center(grid) == (0, 0.5)
    inside = cylinder_mask(grid, 0.45, 0.6)
    @test sum(q[1] for q in nodes(grid)[vec(inside)]) * 2π * prod(grid.h) ≈ π * 0.45^2 * 0.6 rtol = 0.15
    cube = Grid((1.0, 1.0, 1.0); resolution = 10)
    @test count(cylinder_mask(cube, 0.4, 0.6)) == count(ball_mask(Grid((1.0, 1.0); resolution = 10), 0.4)) * 6
    P, _ = dipole(grid, 1)
    @test_throws ArgumentError dipole_source(P, (0.2, 0.5), 1)               # off the axis
    @test_throws ArgumentError dipole_source(P, (0.0, 0.5), 3)               # needs azimuthal_order = 0
    @test_throws ArgumentError dipole_source(P, (0.0, 2.0), 1)
    @test_throws ArgumentError Maxwell3D(grid; ω_pml = ω, azimuthal_order = 2)
    @test_throws ArgumentError Maxwell3D(PolarGrid(1.0; resolution = 8); ω_pml = ω)
    @test_throws ArgumentError box_mask(grid, (0.5, 0.5))
    @test_throws ArgumentError cylinder_mask(PolarGrid(1.0; resolution = 8), 0.5, 0.5)
end

@testset "symmetric matrices, azimuthal order $m" for m in 0:1
    P, _ = dipole(grid, m)
    d = DesignRegion(grid, ball_mask(grid, 0.45); ε_max = 6, projection = SubpixelProjection(8.0))
    ε = material(P, d, rand(MersenneTwister(1), length(d)))
    K, M = stiffness(P, ε), mass(P, ε)
    @test norm(K - transpose(K)) < 1e-14 * norm(K) && norm(M - transpose(M)) < 1e-14 * norm(M)
end

@testset "free space" begin
    g = CylindricalGrid(0.8, 1.2; resolution = 40)
    for m in 0:1
        P, b = dipole(g, m)
        @test vacuum_ldos(P, ω, b) * per_volume(g, m) ≈ ω / 6π rtol = 0.01
    end
    P = ScalarHelmholtz(g; ω_pml = ω)
    @test vacuum_ldos(P, ω, point_source(g, center(g))) / (2π * prod(g.h)) ≈ ω / 4π rtol = 0.005
end

@testset "exact LDOS at the center of a sphere, azimuthal order $m" for m in 0:1
    g = CylindricalGrid(1.0, 2.0; resolution = 40)
    P, b = dipole(g, m)
    for (a, ε, exact) in ((0.4, 2.25, 1.59715), (0.5, 6.0, 5.54328))          # from the l = 1 wave of the sphere
        d = DesignRegion(g, ball_mask(g, a + 0.15); ε_max = ε, projection = SubpixelProjection(Inf))
        p = [clamp(0.5 + 3(a - hypot(r, z - 1)), 0, 1) for (r, z) in nodes(g)[d.indices]]
        @test enhancement(P, material(P, d, p), b) ≈ exact rtol = 0.04
    end
end

@testset "the source's near field stays out of the objective, azimuthal order $m" for m in 0:1
    window, poles = ω + 0.24im, ComplexF64[]
    for resolution in (20, 40)
        g = CylindricalGrid(0.6, 1.0; resolution)
        P, b = dipole(g, m)
        d = DesignRegion(g, cylinder_mask(g, 0.45, 0.6))
        c = CavityProblem(P, d, b, ω)
        seen(; kw...) = ldos_gradient(P, ones(ComplexF64, length(g)), window, b; kw...)[1] / c.ldos_scale
        @test seen(; c.near_field) ≈ 1 rtol = 0.05       # vacuum
        @test seen() > 5                                  # with it
        ε = [1 + 11exp(-(r / 0.4)^6 - ((z - 0.5) / 0.2)^4) + 0im for (r, z) in nodes(g)]
        push!(poles, source_pole(P, ε, ω, b; c.near_field)[1])
    end
    @test poles[1] ≈ poles[2] rtol = 0.05                 # the same on every grid
end

@testset "the wave-speed correction, azimuthal order $m" for m in 0:1
    # the resonance of a smooth disc, against resolution 90
    ω₀ = (1.03216, 1.01149)[m + 1] * ω
    shift(correct_wave_speed) = begin
        g = CylindricalGrid(1.0, 1.6; resolution = 20)
        P, b = dipole(g, m; correct_wave_speed)
        ε = [1 + 7exp(-(r / 0.6)^6 - ((z - 0.8) / 0.25)^4) + 0im for (r, z) in nodes(g)]
        abs(real(resonance(P, ε, ω₀; x0 = b).ω) - ω₀) / ω₀
    end
    @test shift(true) < 0.004 && shift(true) < shift(false) / 2
end

@testset "against the full 3D solver" begin
    blob(r²) = 1 + 3exp(-r² / 0.3^2) + 0im
    g3 = Grid((1.0, 1.0, 1.0); resolution = 14)
    P3 = Maxwell3D(g3; ω_pml = ω)
    b3 = dipole_source(P3, center(g3), 3)
    d3 = DesignRegion(g3, ball_mask(g3, 0.3); ε_max = 4, symmetry = (:mirror_x, :mirror_y, :mirror_z))
    c = CavityProblem(P3, d3, b3, ω)
    ε3 = [blob(sum(abs2, x .- 0.5)) for x in nodes(g3)]
    g = CylindricalGrid(0.5, 1.0; resolution = 40)
    P, b = dipole(g, 0)
    ε = [blob(r^2 + (z - 0.5)^2) for (r, z) in nodes(g)]
    @test ldos(c.physics, ε3, ω, c.source) / c.ldos_scale ≈ enhancement(P, ε, b) rtol = 0.1
end

@testset "gradients: $name" for (name, make) in (
        ("dipole along the axis", g -> dipole(g, 0)),
        ("dipole across the axis", g -> dipole(g, 1)),
        ("scalar", g -> (ScalarHelmholtz(g; ω_pml = ω), point_source(g, center(g)))),
        ("sound", g -> (AcousticHelmholtz(g; ω_pml = ω, ρ_solid = 2.0, κ_solid = 0.5), point_source(g, center(g)))),
    ),
    projection in (TanhProjection(8.0), SubpixelProjection(8.0), SubpixelProjection(Inf))

    P, b = make(grid)
    d = DesignRegion(
        grid,
        ball_mask(grid, 0.45);
        ε_max = 6 + 1e-3im,
        filter_radius = 0.2,
        projection,
        symmetry = :mirror_z,
    )
    p = rand(MersenneTwister(1), length(d))
    θ = material(P, d, p)
    w = randn(MersenneTwister(2), ComplexF64, length(θ))
    @test check_gradient(x -> real(sum(w .* material(P, d, x))), material_vjp(P, d, p, w), p; h = 1e-7)
    gL = ldos_gradient(P, θ, ω, b)[2]
    @test check_gradient(x -> ldos(P, material(P, d, x), ω, b), material_vjp(P, d, p, gL), p; rtol = 1e-4)
    # the mirror halves the unknowns and changes nothing
    c = CavityProblem(P, d, b, ω; normalize = false)
    @test system_size(c.physics) < 0.6system_size(P)
    @test ldos(c.physics, θ, ω, c.source) ≈ ldos(P, θ, ω, b) rtol = 1e-9
end

@testset "optimization, azimuthal order $m" for m in 0:1
    g = CylindricalGrid(0.9, 1.4; resolution = 12)
    P, b = dipole(g, m)
    d = DesignRegion(g, cylinder_mask(g, 0.8, 1.1); ε_max = 12, filter_radius = 0.1, symmetry = :mirror_z)
    result = optimize_binary(CavityProblem(P, d, b, ω), fill(0.5, length(d)); maxeval = 200)
    @test result.value > 20
end

@testset "a stuck start is reported" begin
    # a uniform design in binary mode has hardly any gradient, and its fitted pole lies far from ω
    g = CylindricalGrid(0.9, 1.5; resolution = 16)
    P, b = dipole(g, 0)
    d = DesignRegion(
        g,
        cylinder_mask(g, 0.6, 1.2);
        ε_max = 6,
        filter_radius = 0.1,
        projection = SubpixelProjection(Inf),
        symmetry = :mirror_z,
    )
    problem = CavityProblem(P, d, b, ω)
    for maxeval in (5, 20, 40, 100)
        result = optimize_binary(problem, fill(0.5, length(d)); maxeval)
        @test isfinite(result.value) && real(result.resonance.ω) > ω / 2
    end
end
