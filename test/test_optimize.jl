# Small 1D problem: every supported optimizer configuration must improve the objective
# and satisfy the frequency constraint. Starting point: uniform ε = 6.5 slab, LDOS
# enhancement ≈ 1, nearest resonance ω₀ ≈ 6.1 − 0.18i (target ω = 2π).
ω = 2π
g = Grid(2.0; resolution = 20)
d = DesignRegion(g, box_mask(g, 1.6); ε_max = 12)
b = point_source(g, center(g))
c = CavityProblem(g, d, b, ω)
p0 = fill(0.5, length(d))
inside(r) = abs(real(r.resonance.ω) - ω) <= -imag(r.resonance.ω)     # ω within the linewidth

@testset "augmented Lagrangian, inner $local_algorithm" for local_algorithm in (:CCSAQ, :MMA, :LBFGS, :TNEWTON)
    # measured: CCSAQ / L-BFGS converge (|c| ~ 1e-9) in ~150-220 evaluations, MMA in ~470,
    # TNEWTON reaches |c| ~ 5e-6 by 300
    budget = local_algorithm == :MMA ? 500 : 300
    r = optimize_cavity(c, p0; algorithm = :AUGLAG, local_algorithm, constraint = :equality, maxeval = budget)
    @test r.value > 500
    @test abs(r.constraint) < 1e-4
    @test r.Q > 1000
    @test all(0 .<= r.p .<= 1)
    @test r.evaluations <= budget + 5      # NLopt's TNEWTON treats maxeval as a soft limit
    @test length(r.history.value) == length(r.history.ω₀) == length(r.history.constraint)
end

@testset "augmented Lagrangian with inequality ($constraint)" for constraint in (:above, :below)
    r = optimize_cavity(c, p0; algorithm = :AUGLAG, constraint, maxeval = 300)
    @test r.value > 50
    constraint == :above ? (@test r.constraint >= -1e-4) : (@test r.constraint <= 1e-4)
end

@testset "SLSQP (direct, equality)" begin
    r = optimize_cavity(c, p0; algorithm = :SLSQP, constraint = :equality, maxeval = 150)
    @test r.value > 500
    @test abs(r.constraint) < 1e-4
end

@testset "CCSAQ / MMA (direct, inequality)" begin
    r = optimize_cavity(c, p0; algorithm = :CCSAQ, constraint = :above, maxeval = 150)
    @test r.value > 5 && r.constraint >= -1e-4
    r = optimize_cavity(c, p0; algorithm = :MMA, constraint = :below, maxeval = 150)
    @test r.value > 5 && r.constraint <= 1e-4
end

@testset "NLopt AUGLAG (comparison path) runs" begin
    r = optimize_cavity(c, p0; algorithm = :NLOPT_AUGLAG, maxeval = 60)
    @test all(0 .<= r.p .<= 1)
end

@testset "unconstrained LDOS at fixed ω ($algorithm)" for algorithm in (:CCSAQ, :LBFGS)
    r = optimize_cavity(c, p0; objective = :fixed_frequency_ldos, constraint = :none, algorithm, maxeval = 60)
    @test r.value > 5
    @test isnan(r.history.constraint[1])
end

@testset "bandwidth-averaged LDOS (no eigensolve, no constraint)" begin
    ev0 = CavityEvaluator(c; objective = :averaged_ldos, q_bandwidth = 100, track_resonance = false)
    e0 = evaluate!(ev0, p0)
    @test e0.resonance === nothing                          # one direct solve at ω + iΓ, nothing else
    v0 = e0.value
    r = optimize_cavity(c, p0; objective = :averaged_ldos, q_bandwidth = 100, constraint = :none, maxeval = 100)
    @test r.value > 10v0
    @test all(isnan, r.history.constraint)                 # no eigensolves during the run
    @test abs(real(r.resonance.ω) - ω) / ω < 1 / 100       # the mode moved onto ω by itself
    @test r.Q > 30
end

@testset "bandwidth continuation" begin
    rs = bandwidth_continuation(c, p0; maxeval = 300)
    @test length(rs) == 2
    @test all(isnan, rs[1].history.constraint)              # broad stage: no eigensolves
    @test rs[1].evaluations <= 150                          # at most half the budget
    @test sum(r -> r.evaluations, rs) <= 300 + 5
    @test inside(rs[end])
    @test rs[end].value > 500
    @test_throws ArgumentError bandwidth_continuation(c, p0; q_bandwidth = Inf)
end

@testset "default pipeline" begin
    # measured: one stage converges to LDOS ≈ 1950, Q ≈ 3700 (on the linewidth boundary) by ~40 evaluations
    single = optimize_cavity(c, p0; maxeval = 300, escape = false)
    @test single.value > 1000
    @test inside(single)
    r = optimize_cavity(c, p0; maxeval = 600)
    @test r.value >= 0.99single.value                               # the best design is kept
    @test inside(r)
    @test r.evaluations <= 600
    @test r.return_code in (:STALLED, :MAXEVAL_REACHED, :PRECISION_LIMIT)   # stage control stays internal
    @test length(r.history.value) == length(r.history.ω₀) == length(r.history.constraint)
    # the warm-up ends once ω lies inside a mode's linewidth, before the budget runs out
    short = optimize_cavity(c, p0; maxeval = 40)
    @test short.return_code == :MAXEVAL_REACHED && short.evaluations <= 40
    @test inside(short)
end

@testset "stall rule" begin
    rule = TOH._stall_rule()
    @test !any(rule(1.1^k, k) for k in 1:100)                       # steady log-gain: stay
    flat = TOH._stall_rule()
    @test count(flat(0.0, k) for k in 1:60) > 0                     # stuck (e.g. infeasible): leave
    slow = TOH._stall_rule()
    @test any(slow(k <= 25 ? 10.0^k : 1e25, k) for k in 1:60)       # gain only early on: leave
end

@testset "argument validation" begin
    @test_throws ArgumentError optimize_cavity(c, p0; algorithm = :CCSAQ, constraint = :equality)
    @test_throws ArgumentError optimize_cavity(c, p0; algorithm = :LBFGS, constraint = :above)
    @test_throws ArgumentError optimize_cavity(
        c,
        p0;
        algorithm = :AUGLAG,
        constraint = :equality,
        local_algorithm = :AUGLAG,
    )
    @test_throws ArgumentError optimize_cavity(c, p0; algorithm = :AUGLAG, constraint = :linewidth)
    @test_throws ArgumentError optimize_cavity(c, p0; objective = :nope)
    @test_throws ArgumentError optimize_cavity(c, p0; mode = :nope)
    @test_throws DimensionMismatch optimize_cavity(c, p0[1:3])
    @test_throws ArgumentError optimize_cavity(c, p0; objective = :averaged_ldos, constraint = :none)
end

@testset "precision limit: graceful stop at round-off Q" begin
    # lossless 10λ cavity: Q reaches ~1e15, where Im ω₀ is at round-off level
    gl = Grid(10.0; resolution = 30)
    dl = DesignRegion(gl, box_mask(gl, 10.0); ε_max = 12, symmetry = :mirror)
    cl = CavityProblem(gl, dl, point_source(gl, center(gl)), ω)
    pl = 0.4 .+ 0.2rand(MersenneTwister(4), length(dl))      # measured: hits the floor at ~110 evals
    r = @test_logs (:warn, r"PrecisionLimitError") match_mode = :any optimize_cavity(cl, pl; maxeval = 2000)
    @test r.return_code == :PRECISION_LIMIT
    @test r.evaluations < 2000
    @test isfinite(r.value) && r.value > 0
end

@testset "successive refinement" begin
    prob(w) = CavityProblem(g, DesignRegion(g, box_mask(g, w); ε_max = 12), b, ω)
    rs = successive_refinement(prob, fill(0.5, length(prob(0.8).design)), (0.8, 1.2, 1.6); maxeval = 300)
    @test length(rs) == 3
    @test inside(rs[end])
    @test rs[end].value > rs[1].value
end

@testset "binary step-up at the first stall" begin
    g2 = Grid((1.6, 1.6); resolution = 10)
    d2 = DesignRegion(g2, box_mask(g2, (1.0, 1.0)); ε_max = 12, filter_radius = 0.15, projection = TanhProjection(4.0))
    c2 = CavityProblem(g2, d2, point_source(g2, center(g2)), 2π)
    p2 = 0.4 .+ 0.2rand(MersenneTwister(4), length(d2))
    r = optimize_cavity(c2, p2; maxeval = 200)
    # the result is the exact-step (subpixel) design, not the tanh-projected one
    @test vec(r.ε) ≈ permittivity(TOH._binary(c2).design, r.p)
    @test !(vec(r.ε) ≈ permittivity(d2, r.p))
    @test abs(real(r.resonance.ω) - 2π) <= -imag(r.resonance.ω)
    @test r.value > 10
    # opting out keeps the tanh projection
    r0 = optimize_cavity(c2, p2; maxeval = 200, binarize = false)
    @test vec(r0.ε) ≈ permittivity(d2, r0.p)
end

@testset "lbfgs_box" begin
    # max −½ (p − c)ᵀ H (p − c) on [0,1]ⁿ, stiff along one direction; optimum = clamp(c)
    rngq = MersenneTwister(41)
    n = 20
    v = normalize(randn(rngq, n))
    H = I + 1e6 * v * v'                     # one stiff direction, known in closed form
    ctr = 1.4 .* rand(rngq, n) .- 0.2
    f(p, g) = (r = p .- ctr; g .= -(H * r); -0.5dot(r, H * r))
    for stiff in (() -> nothing, () -> (v, 1e6))
        p, fp, n_eval, code = lbfgs_box(f, fill(0.5, n); maxeval = 2000, stiff)
        # KKT on the box: zero gradient on free coordinates, correct signs on active ones
        g = zeros(n)
        f(p, g)
        free = (p .> 1e-9) .& (p .< 1 - 1e-9)
        @test norm(g[free]) < 1e-4
        @test all(g[p .<= 1e-9] .<= 1e-6) && all(g[p .>= 1 - 1e-9] .>= -1e-6)
        @test fp ≈ f(p, zeros(n))
    end
end

@testset "optimize_grey (1D)" begin
    g = Grid(3.0; resolution = 20)
    d = DesignRegion(g, box_mask(g, 3.0); ε_min = 1, ε_max = 12)
    c = CavityProblem(g, d, point_source(g, center(g)), 2π)
    p0 = 0.4 .+ 0.2rand(MersenneTwister(3), length(d))
    r = optimize_grey(c, p0; maxeval = 400)
    @test r.evaluations <= 400 + 25            # a retraction may finish past the budget
    @test abs(real(r.resonance.ω) - 2π) <= -imag(r.resonance.ω)   # the target lies within the linewidth
    @test r.value > 100 * ldos(c.physics, permittivity(d, p0), 2π, c.source) / c.ldos_scale
    @test length(r.history.value) == length(r.history.ω₀)
end
