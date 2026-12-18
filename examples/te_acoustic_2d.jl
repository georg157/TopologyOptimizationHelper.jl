# The same cavity problem in two other 2D physics: TE (H_z) light and pressure acoustics.
#
#   julia --project=examples examples/te_acoustic_2d.jl       # MAXEVAL=…, RESOLUTION=…
#
# Only the physics changes; the design region, the source and the optimizer are the ones of
# cavity_2d.jl. In TE the design enters the stiffness, −∇·(ε⁻¹∇)u − ω²u = b, and a point source
# is a magnetic dipole. In acoustics the design is a dense, slow solid (ρ = κ = 6 relative to
# the background fluid) and a point source is a monopole. The objective is the LDOS of the
# source in each case: the power it radiates.

using TopologyOptimizationHelper, Random
maxeval = parse(Int, get(ENV, "MAXEVAL", "300"))
res = parse(Int, get(ENV, "RESOLUTION", "15"))

ω = 2π
grid = Grid((4.0, 4.0); resolution = res)
mask = box_mask(grid, (3.0, 3.0))
source = point_source(grid, center(grid) .+ (0.6, -0.4))
p0 = 0.4 .+ 0.2rand(MersenneTwister(1), count(mask))

# TE: ε ∈ [1, 6] with a little loss
te = TEHelmholtz(grid; ω_pml = ω)
d_te = DesignRegion(grid, mask; ε_max = 6 + 1e-4im, filter_radius = 0.1, projection = TanhProjection(8.0))
println("TE        : ", optimize_binary(CavityProblem(te, d_te, source, ω), p0; maxeval))

# Acoustics: the design field is the relative compressibility 1/κ, from 1 (fluid) to 1/6
ac = AcousticHelmholtz(grid; ω_pml = ω, ρ_solid = 6.0, κ_solid = 6.0)
d_ac =
    DesignRegion(grid, mask; ε_min = 1, ε_max = 1 / 6 + 1e-5im, filter_radius = 0.1, projection = TanhProjection(8.0))
println("acoustics : ", optimize_binary(CavityProblem(ac, d_ac, source, ω), p0; maxeval))
