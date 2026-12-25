# The optimizers on small problems: lbfgs_box on a quadratic, optimize_gray in 1D and at the
# round-off limit of Q, optimize_binary in 2D.
ω = 2π

@testset "precision limit: graceful stop at round-off Q" begin
    # lossless 10λ cavity: Q passes 1e15, where Im ω₀ is at round-off level
    gl = Grid(10.0; resolution = 30)
    dl = DesignRegion(gl, box_mask(gl, 10.0); ε_max = 12)
    cl = CavityProblem(gl, dl, point_source(gl, center(gl)), ω)
    pl = 0.4 .+ 0.2rand(MersenneTwister(4), length(dl))
    r = optimize_gray(cl, pl; maxeval = 2000)
    @test r.return_code in (:STALLED, :SUCCESS, :FAILURE)
    @test r.evaluations < 2000
    @test isfinite(r.value) && r.value > 0
end

@testset "why optimize_gray ended" begin
    g = Grid((4.0, 4.0); resolution = 12)
    d = DesignRegion(
        g,
        box_mask(g, (3.0, 3.0));
        ε_max = 6 + 1e-4im,
        filter_radius = 0.15,
        projection = TanhProjection(8.0),
    )
    c = condense(CavityProblem(g, d, point_source(g, center(g)), ω))
    p = 0.4 .+ 0.2rand(MersenneTwister(1), length(d))
    r = optimize_gray(c, p; maxeval = 80, leave = (L, n, resonant) -> n > 20)
    @test r.return_code == :LEFT
    @test 20 < r.evaluations < 80
    @test optimize_gray(c, p; maxeval = 30).return_code == :MAXEVAL_REACHED
    @test optimize_gray(c, p; maxeval = 2).return_code == :MAXEVAL_REACHED
end

@testset "lbfgs_box" begin
    # max −½ (p − c)ᵀ H (p − c) on [0,1]ⁿ, stiff along one direction; optimum = clamp(c)
    rngq = MersenneTwister(41)
    n = 20
    v = normalize(randn(rngq, n))
    H = I + 1e6 * v * v'                     # one stiff direction
    ctr = 1.4 .* rand(rngq, n) .- 0.2
    f(p, g) = (r = p .- ctr; g .= -(H * r); -0.5dot(r, H * r))
    p, fp, n_eval, code = lbfgs_box(f, fill(0.5, n); maxeval = 2000)
    # KKT on the box: zero gradient on free coordinates, correct signs on active ones
    g = zeros(n)
    f(p, g)
    free = (p .> 1e-9) .& (p .< 1 - 1e-9)
    @test norm(g[free]) < 1e-4
    @test all(g[p .<= 1e-9] .<= 1e-6) && all(g[p .>= 1 - 1e-9] .>= -1e-6)
    @test fp ≈ f(p, zeros(n))
end

@testset "optimize_gray (1D)" begin
    g = Grid(3.0; resolution = 20)
    d = DesignRegion(g, box_mask(g, 3.0); ε_min = 1, ε_max = 12)
    c = CavityProblem(g, d, point_source(g, center(g)), 2π)
    p0 = 0.4 .+ 0.2rand(MersenneTwister(3), length(d))
    r = optimize_gray(c, p0; maxeval = 400)
    @test r isa CavityResult
    @test r.evaluations <= 400 + 25            # a retraction may finish past the budget
    @test abs(real(r.resonance.ω) - 2π) <= -imag(r.resonance.ω)   # the target lies within the linewidth
    @test r.value > 100 * ldos(c.physics, permittivity(d, p0), 2π, c.source) / c.ldos_scale
    @test length(r.history.value) == length(r.history.ω₀)
end

@testset "optimize_binary goes on when no pixel moves the resonance" begin
    # so coarse that no pixel of the binary design holds an interface: every gradient is exactly zero there
    g = Grid((1.0, 1.0, 1.0); resolution = 5, dpml = 0.4)
    physics = Maxwell3D(g; ω_pml = 2π)
    d = DesignRegion(
        g,
        box_mask(g, (0.5, 0.5, 0.5));
        ε_max = 6 + 1e-4im,
        filter_radius = 0.2,
        projection = TanhProjection(8.0),
        symmetry = (:mirror_x, :mirror_y, :mirror_z),
    )
    c = CavityProblem(physics, d, dipole_source(physics, center(g), 3), 2π)
    r = optimize_binary(c, range(0.4, 0.6; length = length(d)); maxeval = 30)
    @test isfinite(r.value) && all(isfinite, r.p)
    @test Uriel.Optimize._tangent!([1.0, 2.0], [0.0, 0.0], [0.5, 1.0]) == [1.0, 2.0]
end

@testset "optimize_binary (2D)" begin
    g2 = Grid((1.6, 1.6); resolution = 10)
    d2 = DesignRegion(g2, box_mask(g2, (1.0, 1.0)); ε_max = 12, filter_radius = 0.15, projection = TanhProjection(4.0))
    c2 = CavityProblem(g2, d2, point_source(g2, center(g2)), ω)
    p2 = 0.4 .+ 0.2rand(MersenneTwister(4), length(d2))
    cb = Uriel.Optimize._binary(c2)
    r = optimize_binary(c2, p2; maxeval = 200)
    # the result is the exact-step (subpixel) design, not the tanh-projected one
    @test vec(r.ε) ≈ permittivity(Uriel.Optimize._binary(c2).design, r.p)
    @test !(vec(r.ε) ≈ permittivity(d2, r.p))
    @test abs(real(r.resonance.ω) - ω) <= -imag(r.resonance.ω)
    # where one run ends is chaotic (over 40 seeds the gain on the binary start spans 0.6× to
    # above 1000×, median 160–175×), so the median over several seeds is tested
    gains = map(1:9) do seed
        p = 0.4 .+ 0.2rand(MersenneTwister(seed), length(d2))
        L = ldos(cb.physics, permittivity(cb.design, p), ω, cb.source) / cb.ldos_scale
        optimize_binary(c2, p; maxeval = 200).value / L
    end
    @test sort(gains)[5] > 20
end

@testset "input that has no meaning is refused" begin
    grid = Grid(2.0)
    mask, source = box_mask(grid, 1.0), point_source(grid, center(grid))
    region(; kw...) = DesignRegion(grid, mask; kw...)
    for frequency in (0.0, -ω, NaN, Inf)
        @test_throws ArgumentError CavityProblem(grid, region(), source, frequency)
    end
    @test_throws ArgumentError CavityProblem(ScalarHelmholtz(grid; ω_pml = ω), region(), source, -ω)
    @test_throws ArgumentError CavityProblem(grid, region(), zero(source), ω)
    @test_throws ArgumentError CavityProblem(grid, region(), source .* NaN, ω)
    for filter_radius in (-0.1, NaN, Inf)
        @test_throws ArgumentError region(; filter_radius)
    end
    for metal in (region(; ε_max = -10 + 1im), region(; ε_min = -10 + 1im))
        problem = CavityProblem(grid, metal, source, ω)
        @test_throws "metals" optimize_gray(problem, fill(0.5, length(metal)))
    end
end
