# 3D scalar cavity: a binary design in a cube, with the three mirror symmetries.
#
#   julia --project=examples examples/cavity_3d.jl            # MAXEVAL=…, RESOLUTION=…
#
# 1.6λ cube with 0.5λ PML, 1.4λ design region, ε ∈ [1, 6] with a little loss, source at the
# centre. The scalar Helmholtz equation in 3D (−∇²u − ω²εu = b) is a model of the vector
# problem with the same discretization cost. The three mirrors solve on 1/8 of the grid.
# At RESOLUTION = 20 (17 576 unknowns after symmetry), 1000 LUs take about 2 minutes on
# 4 cores with Pardiso (`set_linear_solver!(:pardiso)` before running). Most random starts give
# L ≈ 9 × 10³, but this one (seed 1) gives 2.7 × 10³ on Julia 1.13: try several (benchmark/README.md).

using TopologyOptimizationHelper, Random
using TopologyOptimizationHelper.Waves: system_size
maxeval = parse(Int, get(ENV, "MAXEVAL", "300"))
res = parse(Int, get(ENV, "RESOLUTION", "12"))

ω = 2π
L = 1.6
grid = Grid((L, L, L); resolution = res, dpml = 0.5)
design = DesignRegion(
    grid,
    box_mask(grid, (L - 0.2, L - 0.2, L - 0.2));
    ε_min = 1,
    ε_max = 6 + 1e-4im,
    filter_radius = 0.1,
    projection = TanhProjection(8.0),
    symmetry = (:mirror_x, :mirror_y, :mirror_z),
)
problem = CavityProblem(grid, design, point_source(grid, center(grid)), ω)
println("unknowns: ", system_size(problem.physics), " (full grid ", length(grid), ")")

p0 = 0.4 .+ 0.2rand(MersenneTwister(1), length(design))
result = optimize_binary(problem, p0; maxeval)
println("binary design: ", result)
