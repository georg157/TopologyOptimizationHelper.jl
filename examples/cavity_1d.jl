# 1D cavity: maximize the LDOS of a resonance at ω = 2π.
#
#   julia --project=examples examples/cavity_1d.jl
#
# Mirrors the 1D study of the paper (Optics Express 34(5), 7629): a point source at the
# center of a 5λ design region, ε ∈ [1, 12], compared with the quarter-wave Fabry–Pérot
# reference design.

using TopologyOptimizationHelper, Random
using TopologyOptimizationHelper.Grids: coordinates
using TopologyOptimizationHelper.Design: fabry_perot_permittivity
maxeval = parse(Int, get(ENV, "MAXEVAL", "500"))

ω = 2π                                   # λ = 1 in units with c = 1
grid = Grid(5.0; resolution = 50)           # 5λ physical region + 0.5λ PML on each side
design = DesignRegion(grid, box_mask(grid, 5.0); ε_min = 1, ε_max = 12)
source = point_source(grid, center(grid))
problem = CavityProblem(grid, design, source, ω)

# climb until the resonance reaches ω, then follow the ridge Re ω̂₀ = ω
result = optimize_gray(problem, 0.4 .+ 0.2rand(MersenneTwister(1), length(design)); maxeval)
println("optimized  : ", result)

ε_fp = ComplexF64[fabry_perot_permittivity(5.0, x) for x in coordinates(grid)[1]]
r_fp = resonance(problem.physics, ε_fp, ω)
println("Fabry–Pérot: Q = ", round(quality_factor(r_fp); sigdigits = 4), ", ω₀ = ", round(r_fp.ω; sigdigits = 7))
