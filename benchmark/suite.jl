# Optimizer benchmark suite: every method on every problem, from the same random starts,
# with the same evaluation budget, scored as a fraction of the problem's LDOS bound.
#
#   julia --project=paper -t 4 benchmark/suite.jl
#   RES=30 SEEDS=1:4 BUDGET=4500 METHODS=default,paper-v1 PROBLEMS=outside julia ... suite.jl
#
# The bound (`ldos_bound`) holds for any structure in the design region, so "fraction of the
# bound" compares problems on one scale and shows how much room is left. Bounds are computed
# once per problem; at RES=30 the 3λ × 3λ region has ~8000 nodes and the dense bound takes a
# long time, so the default resolution is 15.

using TopologyOptimizationHelper, LinearAlgebra, Printf, Random, Statistics

const RES = parse(Float64, get(ENV, "RES", "15"))
const SEEDS = eval(Meta.parse(get(ENV, "SEEDS", "1:4")))
const BUDGET = parse(Int, get(ENV, "BUDGET", "4500"))
const ω = 2π

# ------------------------------------------------------------------------------ problems
# 2D: 4λ × 4λ cell, 3λ × 3λ design region, ε ∈ [1, 6 + 10⁻⁴i] (loss keeps the bound finite),
# minimum feature set by the filter radius; the source placement is what differs.
function cavity_2d(offset, symmetry)
    g = Grid((4.0, 4.0); resolution = RES)
    d = DesignRegion(
        g,
        box_mask(g, (3.0, 3.0));
        ε_max = 6 + 1e-4im,
        filter_radius = 0.1,
        projection = TanhProjection(8.0),
        symmetry,
    )
    CavityProblem(g, d, point_source(g, center(g) .+ offset), ω)
end
function cavity_1d()
    g = Grid(5.0; resolution = 2RES)
    d = DesignRegion(g, box_mask(g, 5.0); ε_max = 12 + 1e-3im)
    CavityProblem(g, d, point_source(g, center(g)), ω)
end
const PROBLEMS = Dict(
    "outside" => () -> cavity_2d((0.0, -1.7), :mirror_x),           # source 0.2λ below the region
    "centred" => () -> cavity_2d((0.0, 0.0), (:mirror_x, :mirror_y)),
    "offcentre" => () -> cavity_2d((0.6, -0.4), ()),               # no symmetry at all
    "1d" => cavity_1d,
)

# ------------------------------------------------------------------------------- methods
# Every method gets the same total budget and returns a CavityResult whose `value` is the
# resonant LDOS (LDOS at Re ω₀) of a design with Re ω₀ ≈ ω.
function liang_johnson(c, p0)       # bandwidth-averaged LDOS, window narrowed in stages, then frequency snap
    p, used, snap = p0, 0, min(300, BUDGET ÷ 5)
    for q in (30, 300, 3000, 30000)
        r = optimize_cavity(
            c,
            p;
            objective = :averaged_ldos,
            q_bandwidth = q,
            constraint = :none,
            escape = false,
            maxeval = (BUDGET - snap) ÷ 4,
        )
        p, used = r.p, used + r.evaluations
    end
    optimize_cavity(c, p; escape = false, maxeval = BUDGET - used)
end
const METHODS = Dict(
    "default" => (c, p0) -> optimize_cavity(c, p0; maxeval = BUDGET),
    "single" => (c, p0) -> optimize_cavity(c, p0; maxeval = BUDGET, escape = false),
    # the paper's formulation: CCSA with Re ω₀ ≥ ω, linear LDOS, nearest mode, ftol 1e-4
    "paper-v1" =>
        (c, p0) -> optimize_cavity(
            c,
            p0;
            constraint = :above,
            algorithm = :CCSAQ,
            mode = :nearest,
            logscale = false,
            ftol_rel = 1e-4,
            maxeval = BUDGET,
            escape = false,
        ),
    "liang-johnson" => liang_johnson,
)

pick(var, all) = haskey(ENV, var) ? split(ENV[var], ",") : sort(collect(keys(all)))
problems, methods = pick("PROBLEMS", PROBLEMS), pick("METHODS", METHODS)
LinearAlgebra.BLAS.set_num_threads(1)
println("res $RES, budget $BUDGET, seeds $SEEDS, $(Threads.nthreads()) threads")

for pname in problems
    c = PROBLEMS[pname]()
    t = @elapsed bound, _ = ldos_bound(c)
    @printf("\n%s: %d design variables, LDOS bound %.4g (%.0f s)\n", pname, length(c.design), bound, t)
    @printf("  %-14s %12s %12s %12s %10s %8s\n", "method", "median LDOS", "min", "max", "of bound", "s/run")
    for mname in methods
        runs = Vector{Any}(undef, length(SEEDS))
        Threads.@threads for k in eachindex(SEEDS)
            p0 = 0.4 .+ 0.2rand(MersenneTwister(100 + SEEDS[k]), length(c.design))
            secs = @elapsed r = METHODS[mname](c, p0)
            ok = abs(r.constraint) <= 1e-4          # a run that ends off frequency scores 0
            get(ENV, "VERBOSE", "0") == "1" && println("    $mname seed $(SEEDS[k]): ", r)
            runs[k] = (ok ? r.value : 0.0, secs)
        end
        v = first.(runs)
        @printf(
            "  %-14s %12.4g %12.4g %12.4g %9.1f%% %8.0f\n",
            mname,
            median(v),
            minimum(v),
            maximum(v),
            100median(v) / bound,
            mean(last.(runs))
        )
    end
end
