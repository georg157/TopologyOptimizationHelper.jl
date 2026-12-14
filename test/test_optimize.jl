# Small 1D problem: every supported optimizer configuration must improve the objective
# and satisfy the frequency constraint. Starting point: uniform ε = 6.5 slab, LDOS
# enhancement ≈ 1, nearest resonance ω₀ ≈ 6.1 − 0.18i (target ω = 2π).
ω = 2π
g = Grid(2.0; resolution = 20)
d = DesignRegion(g, box_mask(g, 1.6); ε_max = 12)
b = point_source(g, center(g))
c = CavityProblem(g, d, b, ω)
p0 = fill(0.5, length(d))

@testset "augmented Lagrangian, inner $local_algorithm" for local_algorithm in (:CCSAQ, :MMA, :LBFGS, :TNEWTON)
    # measured: CCSAQ / L-BFGS converge (|c| ~ 1e-9) in ~150-220 evaluations, MMA in ~470,
    # TNEWTON reaches |c| ~ 5e-6 by 300
    budget = local_algorithm == :MMA ? 500 : 300
    r = optimize_cavity(c, p0; algorithm = :AUGLAG, local_algorithm, constraint = :equality, maxeval = budget)
    @test r.value > 500
    @test abs(r.constraint) < 1e-4
    @test r.Q > 1000
    @test all(0 .<= r.p .<= 1)
    @test r.evaluations <= budget + 2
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
    r = optimize_cavity(c, p0; objective = :ldos, constraint = :none, algorithm, maxeval = 60)
    @test r.value > 5
    @test isnan(r.history.constraint[1])
end

@testset "Q objective" begin
    r = optimize_cavity(c, p0; objective = :q, maxeval = 150)
    @test r.Q > 100 && abs(r.constraint) < 1e-3
end

@testset "argument validation" begin
    @test_throws ArgumentError optimize_cavity(c, p0; algorithm = :CCSAQ, constraint = :equality)
    @test_throws ArgumentError optimize_cavity(c, p0; algorithm = :LBFGS, constraint = :above)
    @test_throws ArgumentError optimize_cavity(c, p0; local_algorithm = :AUGLAG)
    @test_throws ArgumentError optimize_cavity(c, p0; objective = :nope)
    @test_throws ArgumentError optimize_cavity(c, p0; mode = :nope)
    @test_throws DimensionMismatch optimize_cavity(c, p0[1:3])
    @test_throws ArgumentError optimize_cavity(c, p0; escape = :nope)
    @test_throws ArgumentError optimize_cavity(c, p0; escape = :modal, objective = :q)
    @test_throws ArgumentError optimize_cavity(c, p0; escape = :modal, algorithm = :SLSQP)
end

@testset "stall / bounce detection" begin
    gain(a, b) = b - a                                      # log-scale gains
    @test !TOH._stalled([1.0, 2.0, 3.0, 4.0], [1.0, 0.5, 0.2, 0.1], 3, 0.01, 1e-5, gain)  # improving
    @test TOH._stalled([1.0, 1.001, 1.002, 1.002], [0, 0, 0, 0], 3, 0.01, 1e-5, gain)     # flat, feasible
    @test !TOH._stalled([1.0, 1.001, 1.002, 1.002], [1, 0.4, 0.1, 0.01], 3, 0.01, 1e-5, gain)  # c improving
    @test TOH._stalled([1.0, 2.0, 1.5, 2.5, 1.8, 2.6], zeros(6), 3, 0.01, 1e-5, gain)     # bouncing
end

@testset "escape to modal Q/V and back" begin
    # force the detector to fire early (any gain < 10 counts as a stall)
    r = optimize_cavity(c, p0; escape = :modal, escape_patience = 1, stall_tol = 10, maxeval = 400)
    @test length(r.phases) >= 3                             # switched out and back at least once
    @test any(ph -> ph.second == :modal_ldos, r.phases)
    @test r.phases[end].second == :resonant_ldos
    @test r.value > 500 && abs(r.constraint) < 1e-3
end

@testset "precision limit: graceful stop at round-off Q" begin
    # lossless 10λ cavity: Q reaches ~1e15, where Im ω₀ is at round-off level
    gl = Grid(10.0; resolution = 30)
    dl = DesignRegion(gl, box_mask(gl, 10.0); ε_max = 12, symmetry = :mirror)
    cl = CavityProblem(gl, dl, point_source(gl, center(gl)), ω)
    pl = 0.4 .+ 0.2rand(MersenneTwister(3), length(dl))      # measured: hits the floor at ~100 evals
    r = @test_logs (:warn, r"PrecisionLimitError") match_mode = :any optimize_cavity(cl, pl; maxeval = 2000)
    @test r.return_code == :PRECISION_LIMIT
    @test r.evaluations < 2000
    @test isfinite(r.value) && r.value > 0
end

@testset "successive refinement" begin
    prob(w) = CavityProblem(g, DesignRegion(g, box_mask(g, w); ε_max = 12), b, ω)
    rs = successive_refinement(prob, fill(0.5, length(prob(0.8).design)), (0.8, 1.2, 1.6); maxeval = 300)
    @test length(rs) == 3
    @test abs(rs[end].constraint) < 1e-4
    @test rs[end].value > rs[1].value
end
