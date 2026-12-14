# Paper figure: TODO(fig #) — 2D cavities (pengning.jl / new_2d_results.ipynb at tag paper-v1):
# 4λ × 4λ domain, 3λ × 3λ design region, ε = 1 + 5ρ + 10⁻⁴i ρ, source 1.7λ below center.
#
#   RESOLUTION=40 MAXEVAL=20000 julia --project=paper paper/cavity_2d.jl   # paper budgets
#
# Cite: Optics Express 34(5), 7629 — https://opg.optica.org/oe/fulltext.cfm?uri=oe-34-5-7629

using TopologyOptimizationHelper, DelimitedFiles
out = mkpath(joinpath(@__DIR__, "results"))
res = parse(Int, get(ENV, "RESOLUTION", "20"))
maxeval = parse(Int, get(ENV, "MAXEVAL", "1000"))
ω = 2π
grid = Grid((4.0, 4.0); resolution = res)
design = DesignRegion(grid, box_mask(grid, (3.0, 3.0)); ε_min = 1, ε_max = 6 + 1e-4im)
offset = -round(Int, res * (0.2 + 1.5))
I = CartesianIndex(size(grid)[1] ÷ 2, size(grid)[2] ÷ 2 + offset)
prob = CavityProblem(grid, design, point_source(grid, I), ω)

init = optimize_cavity(
    prob,
    zeros(length(design));
    objective = :fixed_frequency_ldos,
    constraint = :none,
    algorithm = :CCSAQ,
    logscale = false,
    maxeval = min(1000, maxeval),
)
eq = optimize_cavity(prob, init.p; constraint = :equality, maxeval)
println("init: ", init, "\nopt : ", eq)
writedlm(joinpath(out, "cavity_2d_eps_init.csv"), real.(init.ε), ',')
writedlm(joinpath(out, "cavity_2d_eps_opt.csv"), real.(eq.ε), ',')
writedlm(
    joinpath(out, "cavity_2d_history.csv"),
    hcat(eq.history.value, real.(eq.history.ω₀), imag.(eq.history.ω₀)),
    ',',
)
