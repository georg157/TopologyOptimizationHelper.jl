# Paper figure: TODO(fig #) — successive refinement: grow the design region stage by stage
# (succ_ref in base_1d_results.ipynb at tag paper-v1).
#
#   julia --project=paper paper/successive_refinement_1d.jl
#
# Cite: Optics Express 34(5), 7629 — https://opg.optica.org/oe/fulltext.cfm?uri=oe-34-5-7629

using TopologyOptimizationHelper, DelimitedFiles
out = mkpath(joinpath(@__DIR__, "results"))
L, res, ω = 5.0, 50, 2π
grid = Grid(L; resolution = res)
src = point_source(grid, center(grid))
problem(w) = CavityProblem(grid, DesignRegion(grid, box_mask(grid, w); ε_min = 1, ε_max = 12), src, ω)
widths = 1.0:1.0:L
rs = successive_refinement(problem, fill(0.5, length(problem(first(widths)).design)), widths; maxeval = 300)
writedlm(
    joinpath(out, "successive_refinement_1d.csv"),
    hcat(collect(widths), [r.value for r in rs], [r.Q for r in rs], [real(r.resonance.ω) for r in rs]),
    ',',
)
foreach(((w, r),) -> println("width $w: ", r), zip(widths, rs))
