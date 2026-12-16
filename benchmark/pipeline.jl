# End-to-end optimizer benchmark: 3 source placements × 4 seeds on the 2D paper geometry at an
# equal evaluation budget. Each run prints one summary line and writes its history (value,
# ω₀ per evaluation) so that budget studies need no rerun.
#
#   julia --project=<env with TopologyOptimizationHelper> benchmark/pipeline.jl METHOD CASE SEED [RES] [BUDGET] [OUTDIR]
#
#   METHOD  default  : optimize_cavity defaults (linewidth constraint, Purcell selection, CCSAQ, escapes)
#           paper    : the paper's pipeline: ≤1000 fixed-frequency log-LDOS steps, then CCSAQ on
#                      log LDOS with Re ω₀ ≥ ω and nearest-mode selection
#           al_lbfgs : the default pipeline with the augmented Lagrangian + L-BFGS (log LDOS)
#           rescont  : resolution_continuation over RES/2 and RES (same random start, transferred)
#   CASE    cen (source at the centre, C2v symmetry) · off (off-centre, no symmetry) ·
#           out (source outside the design region, mirror symmetry)
#
# The score is the LDOS at Re ω₀ of the best design whose resonance contains ω within its
# linewidth, |Re ω₀ − ω| ≤ −Im ω₀. Defaults: RES = 30, BUDGET = 4500, OUTDIR = benchmark/results.
using TopologyOptimizationHelper, Random, LinearAlgebra, Printf
LinearAlgebra.BLAS.set_num_threads(1)

method, case, seed = ARGS[1], ARGS[2], parse(Int, ARGS[3])
res = length(ARGS) >= 4 ? parse(Float64, ARGS[4]) : 30.0
budget = length(ARGS) >= 5 ? parse(Int, ARGS[5]) : 4500
outdir = length(ARGS) >= 6 ? ARGS[6] : joinpath(@__DIR__, "results")
mkpath(outdir)

ω = 2π
g = Grid((4.0, 4.0); resolution = res)
sym, src =
    case == "out" ? (:mirror_x, (0.0, -1.7)) :
    case == "cen" ? ((:mirror_x, :mirror_y), (0.0, 0.0)) :
    case == "off" ? ((), (0.6, -0.4)) : error("CASE must be cen, off or out")
_design(g) = DesignRegion(
    g,
    box_mask(g, (3.0, 3.0));
    ε_max = 6 + 1e-4im,
    filter_radius = 0.1,
    projection = TanhProjection(8.0),
    symmetry = sym,
)
design = _design(g)
function problem_at(r)
    gr = Grid((4.0, 4.0); resolution = r)
    CavityProblem(gr, _design(gr), point_source(gr, center(gr) .+ src), ω)
end
c = CavityProblem(g, design, point_source(g, center(g) .+ src), ω)
p0 = 0.4 .+ 0.2rand(MersenneTwister(100 + seed), length(c.design))

function run_method()
    if method == "default"
        return [optimize_cavity(c, p0; maxeval = budget)]
    elseif method == "paper"
        r1 = optimize_cavity(
            c,
            p0;
            objective = :fixed_frequency_ldos,
            logscale = true,
            constraint = :none,
            algorithm = :CCSAQ,
            maxeval = min(1000, budget),
            escape = false,
        )
        r2 = optimize_cavity(
            c,
            r1.p;
            constraint = :above,
            algorithm = :CCSAQ,
            mode = :nearest,
            logscale = true,
            maxeval = budget - r1.evaluations,
            escape = false,
        )
        return [r1, r2]
    elseif method == "rescont"     # resolution continuation: RES/2, then RES
        cs = [problem_at(res / 2), problem_at(res)]
        pc = transfer_design(c.design, cs[1].design, p0)
        return resolution_continuation(cs, pc; maxeval = budget)
    elseif method == "al_lbfgs"
        return [
            optimize_cavity(c, p0; maxeval = budget, algorithm = :AUGLAG, local_algorithm = :LBFGS, logscale = true),
        ]
    end
    error("unknown METHOD $method")
end

t = @elapsed rs = run_method()
r = rs[end]
inside(w) = abs(real(w) - ω) <= -imag(w)
ok = r.resonance !== nothing && inside(r.resonance.ω)
@printf(
    "%s %-9s seed %d res %g | %.3e (Q %.1e, inside %s) %s %d ev %.0fs\n",
    case,
    method,
    seed,
    res,
    ok ? r.value : 0.0,
    r.Q,
    ok,
    r.return_code,
    sum(x -> x.evaluations, rs),
    t
)
open(joinpath(outdir, "$(method)_$(case)_$(seed)_res$(Int(res)).csv"), "w") do io
    println(io, "evaluation,value,re_omega0,im_omega0")
    k = 0
    for x in rs, i in eachindex(x.history.value)
        k += 1
        w = x.history.ω₀[i]
        println(io, k, ",", x.history.value[i], ",", real(w), ",", imag(w))
    end
end
