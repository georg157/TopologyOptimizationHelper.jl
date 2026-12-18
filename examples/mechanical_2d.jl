# 2D mechanical resonator limited by anchor loss (plane stress).
#
#   julia --project=examples examples/mechanical_2d.jl
#
# A two-material elastic design region sits inside a stiff substrate that extends into a
# PML on every side, so any vibration that reaches the substrate is lost ("anchor loss").
# Maximizing the power a point force injects at the target frequency (the mechanical LDOS)
# drives the optimizer to build a high-Q mode at the force that the design itself isolates
# from the substrate, typically with a phononic-crystal-like shield.
#
# Materials, in units of the stiff one: stiff (E = 1, ρ = 1) and a soft, light one with
# roughly the steel/epoxy contrast (E = 0.02, ρ = 0.15). Both moduli and densities are
# interpolated linearly, so neither phase is a near-void that would host spurious modes.

using TopologyOptimizationHelper, Random
maxeval = parse(Int, get(ENV, "MAXEVAL", "300"))
res = parse(Int, get(ENV, "RESOLUTION", "20"))

E_soft, ρ_soft, ν = 0.02, 0.15, 0.3
c_shear = sqrt(1 / (2 * (1 + ν)))       # shear-wave speed of the stiff substrate
ω = 2π * c_shear                         # shear wavelength in the substrate = 1

grid = Grid((4.0, 4.0); resolution = res)
physics = Elasticity2D(
    grid;
    ω_pml = ω,
    ν,
    modulus = (x -> E_soft + (1 - E_soft) * x, x -> (1 - E_soft) + 0 * x),
    density = (x -> ρ_soft + (1 - ρ_soft) * x, x -> (1 - ρ_soft) + 0 * x),
)
# The design "permittivity" is the stiff-material fraction: 0 = soft, 1 = stiff (= substrate).
design = DesignRegion(
    grid,
    box_mask(grid, (2.6, 2.6));
    ε_background = 1,
    ε_min = 0,
    ε_max = 1,
    filter_radius = 0.1,
    projection = TanhProjection(8.0),
)
force = point_force(grid, center(grid), (1.0, 0.0))   # horizontal force at the centre
problem = CavityProblem(physics, design, force, ω)

p0 = 0.4 .+ 0.2rand(MersenneTwister(1), length(design))
result = optimize_binary(problem, p0; maxeval)   # binary: solid or soft, nothing between
println(result)
