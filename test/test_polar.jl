# Polar and radial grids against exact answers, against each other and against a square grid

ω = 2π
rings(g) = [q[1] for q in Iterators.product(coordinates(g)...)]
polar, radial = PolarGrid(0.9; resolution = 12), RadialGrid(0.9; resolution = 12)

@testset "grid" begin
    @test size(polar) == (17, 68) && size(radial) == (17,)
    @test center(polar) == (0, 0) && center(radial) == (0,)
    @test sum(rings(polar)) * prod(polar.h) ≈ π * (17polar.h[1])^2                # cell areas fill the disc
    @test vec(any(ball_mask(polar, 0.6); dims = 2)) == ball_mask(radial, 0.6)
    square = box_mask(polar, (0.8, 0.6))
    @test sum(rings(polar)[square]) * prod(polar.h) ≈ 0.48 rtol = 0.05
    @test nearest_index(polar, (0.5, -0.1)) == nearest_index(polar, (0.5, 2π - 0.1))
    @test_throws ArgumentError box_mask(radial, 0.5)
    @test_throws ArgumentError point_source(polar, (2.0, 0.0))
    @test_throws ArgumentError symmetry_map(radial, ball_mask(radial, 0.6), (:mirror_x,))
    @test_throws ArgumentError Elasticity2D(polar; ω_pml = ω, modulus = (1, 2), density = (1, 2))
    # the symmetries move points as on a square
    x = Uriel.Grids._positions(polar)
    for (s, move) in
        ((:mirror_x, p -> (-p[1], p[2])), (:mirror_y, p -> (p[1], -p[2])), (:c2, p -> .-p), (:c4, p -> (-p[2], p[1])))
        @test all(hypot((x[Uriel.Grids._image(s, I, polar)] .- move(x[I]))...) < 1e-12 for I in CartesianIndices(x))
    end
end

@testset "symmetric matrices, vacuum LDOS" begin
    for g in (polar, radial), P in (ScalarHelmholtz(g; ω_pml = ω), TEHelmholtz(g; ω_pml = ω))
        K = stiffness(P, ComplexF64.(1 .+ 5rand(MersenneTwister(1), length(g))))
        @test norm(K - transpose(K)) < 1e-14 * norm(K)
    end
    g = PolarGrid(1.5; resolution = 20)
    P = ScalarHelmholtz(g; ω_pml = ω)
    for point in ((0, 0), (0.01, 1.0), (0.8, 0.3))                                # Im G = 1/4 everywhere
        @test vacuum_ldos(P, ω, point_source(g, point)) / prod(g.h) ≈ 1 / 4 rtol = 0.02
    end
end

@testset "exact LDOS at the center of a disc, ε = 6" begin
    # (radius, exact enhancement), from Hankel functions in and around the disc
    exact = [
        (0.84, 1.3032792740),
        (0.89, 1.5828691306),
        (0.94, 0.4912394264),
        (0.99, 0.4427801883),
        (1.04, 1.1521906072),
        (1.09, 1.7879628752),
        (1.14, 0.5176546119),
        (1.19, 0.4298705242),
    ]
    function rms(res, correct_wave_speed)
        g = RadialGrid(1.5; resolution = res)
        P, h, b = ScalarHelmholtz(g; ω_pml = ω, correct_wave_speed), g.h[1], point_source(g, 0)
        err = map(exact) do (a, enhancement)
            fill = [clamp((a^2 - (r - h / 2)^2) / 2r / h, 0, 1) for r in rings(g)]
            ldos(P, 1 .+ 5fill .+ 0im, ω, b) / vacuum_ldos(P, ω, b) - enhancement
        end
        sqrt(sum(abs2, err) / length(err))
    end
    @test rms(40, true) < 0.03 && rms(160, true) < 0.001
    @test rms(80, false) < 0.08 && rms(80, true) < rms(80, false) / 10            # the wave-speed correction helps here too
end

@testset "exact modes of a disc, ε = 6: $name" for (name, make, x₀) in (
    ("E_z", ScalarHelmholtz, 3.4991698825713367 - 0.00527059539300012im),
    ("H_z", TEHelmholtz, 3.401236014241 - 0.02000689969523im),
)
    a = real(x₀) / ω
    g = PolarGrid(a + 0.5; resolution = 40, dpml = 1.0)
    d = DesignRegion(g, ball_mask(g, a + 0.2); ε_max = 6, projection = SubpixelProjection(Inf))
    P = make(g; ω_pml = ω)
    ω₀ = resonance(P, material(P, d, clamp.(0.5 .+ 2 .* (a .- rings(g)[d.indices]), 0, 1)), x₀ / a).ω * a
    @test real(ω₀) ≈ real(x₀) rtol = 0.01
    @test imag(ω₀) ≈ imag(x₀) rtol = 0.1
end

@testset "the same structure on every grid" begin
    # a circular design: one ring of the radial grid is a circle of the polar one
    res = 20
    grids = (RadialGrid(1.5; resolution = res), PolarGrid(1.5; resolution = res))
    enhancement(g, ε, b, P = ScalarHelmholtz(g; ω_pml = ω, correct_wave_speed = false)) =
        ldos(P, ε, ω, b) / vacuum_ldos(P, ω, b)
    for (filter_radius, rtol) in ((0, 1e-10), (0.1, 3e-3))
        r, p = map(grids) do g
            d = DesignRegion(
                g,
                annulus_mask(g, 0.2, 1.2);
                ε_max = 3 + 1e-3im,
                filter_radius,
                projection = SubpixelProjection(Inf),
            )
            P = ScalarHelmholtz(g; ω_pml = ω, correct_wave_speed = false)
            enhancement(g, material(P, d, 0.5 .+ 0.5cos.(9 .* rings(g)[d.indices] .+ 1)), point_source(g, center(g)))
        end
        @test r ≈ p rtol = rtol
    end
    # no symmetry at all, source off center, against a square grid
    g, s = grids[2], Grid((3.0, 3.0); resolution = res)
    blob(x, y) = 1 + 4exp(-((x - 0.4)^2 + 2(y + 0.3)^2) / 0.08) + 0im
    εg, εs = blob.(first.(Uriel.Grids._positions(g)), last.(Uriel.Grids._positions(g))),
    [blob(x - 1.5, y - 1.5) for x in coordinates(s)[1], y in coordinates(s)[2]]
    @test enhancement(g, vec(εg), point_source(g, (hypot(0.6, 0.5), atan(0.5, 0.6)))) ≈
          enhancement(s, vec(εs), point_source(s, (2.1, 2.0))) rtol = 0.01
end

@testset "gradients: $(nameof(make)), $name" for make in (ScalarHelmholtz, TEHelmholtz),
    (name, g, symmetry) in (("radial", radial, ()), ("polar", polar, (:mirror_y, :c4))),
    projection in (TanhProjection(8.0), SubpixelProjection(8.0), SubpixelProjection(Inf))

    P, b = make(g; ω_pml = ω), point_source(g, center(g))
    d = DesignRegion(g, ball_mask(g, 0.8); ε_max = 6 + 1e-3im, filter_radius = 0.2, projection, symmetry)
    p = rand(MersenneTwister(1), length(d))
    θ = material(P, d, p)
    w = randn(MersenneTwister(2), ComplexF64, length(θ))
    @test check_gradient(x -> real(sum(w .* material(P, d, x))), material_vjp(P, d, p, w), p)
    gL = ldos_gradient(P, θ, ω, b)[2]
    @test check_gradient(x -> ldos(P, material(P, d, x), ω, b), material_vjp(P, d, p, gL), p; rtol = 1e-4)
end

@testset "optimization on a $name grid" for (name, g, symmetry) in
                                            (("radial", radial, ()), ("polar", polar, (:mirror_x, :mirror_y)))
    P, b = ScalarHelmholtz(g; ω_pml = ω), point_source(g, center(g))
    d = DesignRegion(g, ball_mask(g, 0.8); ε_max = 12, filter_radius = 0.1, symmetry)
    problem = CavityProblem(P, d, b, ω)
    result = optimize_binary(problem, fill(0.5, length(d)); maxeval = 300)
    @test result.value > 1000
end
