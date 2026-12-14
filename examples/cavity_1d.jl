# 1D cavity: maximize the LDOS at the resonance, with the resonance pinned to ω = 2π.
#
#   julia --project=examples examples/cavity_1d.jl
#
# Mirrors the 1D study of the paper (Optics Express 34(5), 7629): a point source at the
# center of a 5λ design region, ε ∈ [1, 12], compared with the quarter-wave Fabry–Pérot
# reference design.

using TopologyOptimizationHelper
maxeval = parse(Int, get(ENV, "MAXEVAL", "500"))

ω = 2π                                   # λ = 1 in units with c = 1
grid = Grid(5.0; resolution = 50)           # 5λ physical region + 0.5λ PML on each side
design = DesignRegion(grid, box_mask(grid, 5.0); ε_min = 1, ε_max = 12)
source = point_source(grid, center(grid))
problem = CavityProblem(grid, design, source, ω)

# Step 1: LDOS at fixed ω (cheap, no eigensolves) to get a good starting point.
warm = optimize_cavity(
    problem,
    zeros(length(design));
    objective = :fixed_frequency_ldos,
    constraint = :none,
    algorithm = :CCSAQ,
    maxeval = maxeval ÷ 5,
)
# Step 2: LDOS at Re ω₀ with Re ω₀ = ω, augmented Lagrangian + CCSAQ (the defaults).
result = optimize_cavity(problem, warm.p; maxeval)

println("warm start : ", warm)
println("optimized  : ", result)

ε_fp = ComplexF64[fabry_perot_permittivity(5.0, x) for x in coordinates(grid)[1]]
r_fp = resonance(problem.physics, ε_fp, ω)
println("Fabry–Pérot: Q = ", round(quality_factor(r_fp); sigdigits = 4), ", ω₀ = ", round(r_fp.ω; sigdigits = 7))
