# 2D cavity (E_z polarization): a binary design with filtering and subpixel projection.
#
#   julia --project=examples examples/cavity_2d.jl            # MAXEVAL=…, RESOLUTION=…
#
# Configuration of the paper's 2D runs (Optics Express 34(5), 7629): 4λ × 4λ domain,
# 3λ × 3λ design region, ε ∈ [1, 6] with a little loss, source offset 1.7λ below center.
# `optimize_binary` alternates gray (tanh) and exactly binary stages, with no β schedule.

using TopologyOptimizationHelper, Random
maxeval = parse(Int, get(ENV, "MAXEVAL", "1000"))
res = parse(Int, get(ENV, "RESOLUTION", "20"))

ω = 2π
grid = Grid((4.0, 4.0); resolution = res)
mask = box_mask(grid, (3.0, 3.0))
source = point_source(grid, center(grid) .+ (0.0, -1.7))

# The source sits on the vertical center line, so mirror symmetry x ↦ −x is free to impose:
# it halves the design variables and keeps the mode's parity fixed.
design = DesignRegion(
    grid,
    mask;
    ε_min = 1,
    ε_max = 6 + 1e-4im,
    filter_radius = 0.1,
    projection = TanhProjection(8.0),
    symmetry = :mirror_x,
)
problem = CavityProblem(grid, design, source, ω)

p0 = 0.4 .+ 0.2rand(MersenneTwister(1), length(design))
result = optimize_binary(problem, p0; maxeval)
println("binary design: ", result)
