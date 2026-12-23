# 3D photonic cavity with the full vector Maxwell equations: a binary design in a cube.
#
#   julia --project=examples examples/maxwell_3d.jl           # MAXEVAL=…, RESOLUTION=…
#
# 1.6λ cube with 0.5λ PML, 1.4λ design region, ε ∈ [1, 6] with a little loss, a z-polarized
# electric dipole at the centre. `Maxwell3D` puts E on the edges of a Yee grid (three
# unknowns per node); the three mirrors (the dipole is even under x and y, odd under z)
# solve on 1/8 of it. Call `set_linear_solver!(:pardiso)` first for multithreaded factorizations.

using TopologyOptimizationHelper, Random
using TopologyOptimizationHelper.Waves: system_size
maxeval = parse(Int, get(ENV, "MAXEVAL", "300"))
res = parse(Int, get(ENV, "RESOLUTION", "10"))

ω = 2π
L = 1.6
grid = Grid((L, L, L); resolution = res, dpml = 0.5)
physics = Maxwell3D(grid; ω_pml = ω)
design = DesignRegion(
    grid,
    box_mask(grid, (L - 0.2, L - 0.2, L - 0.2));
    ε_min = 1,
    ε_max = 6 + 1e-4im,
    filter_radius = 0.1,
    projection = TanhProjection(8.0),
    symmetry = (:mirror_x, :mirror_y, :mirror_z),
)
problem = CavityProblem(physics, design, dipole_source(physics, center(grid), 3), ω)
println("unknowns: ", system_size(problem.physics), " (full grid ", system_size(physics), ")")

p0 = 0.4 .+ 0.2rand(MersenneTwister(1), length(design))
result = optimize_binary(problem, p0; maxeval)
println("binary design: ", result)
