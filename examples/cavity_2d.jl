# 2D cavity (E_z polarization) with filtering and projection.
#
#   julia --project=examples examples/cavity_2d.jl
#
# Configuration of the paper's 2D runs (Optics Express 34(5), 7629): 4λ × 4λ domain,
# 3λ × 3λ design region, ε ∈ [1, 6] with a little loss, source offset 1.7λ below center.
# Uses β-continuation: increasing projection sharpness between stages.

using TopologyOptimizationHelper
maxeval = parse(Int, get(ENV, "MAXEVAL", "300"))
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

p = fill(0.5, length(design))
result = nothing
for β in (8.0, 16.0, 32.0)
    global problem = CavityProblem(grid, with_projection(design, TanhProjection(β)), source, ω)
    global result = optimize_cavity(problem, p; maxeval)
    global p = result.p
    println("β = $β: ", result)
end

# Final polish with β = ∞ and sub-pixel smoothing (keeps gradients for a binary design).
problem = CavityProblem(grid, with_projection(design, SubpixelProjection(Inf)), source, ω)
result = optimize_cavity(problem, p; maxeval)
println("β = ∞ (subpixel): ", result)
