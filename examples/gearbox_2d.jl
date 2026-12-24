# Gearbox cavity: a disc with 8-fold teeth against the best circular rings, for a source at its center (E_z).
#
#   julia --project=examples examples/gearbox_2d.jl          # MAXEVAL=…, RESOLUTION=…
#
# Geometry and material of the smallest cavity in Fig. 3(c) of "Gearbox cavities: Ultrahigh wave confinement via broken
# rotational symmetry" (arXiv:2610.42003): ε ∈ {1, 3}, radii from 0.2λ to 1.9λ. Rings only reflect the source's wave. Teeth turn
# it into a wave of high angular momentum, which stays trapped like in a whispering-gallery resonator.

using Uriel, Random
using Uriel.Design: density_from_permittivity
using Uriel.Grids: coordinates
maxeval = parse(Int, get(ENV, "MAXEVAL", "500"))
res = parse(Int, get(ENV, "RESOLUTION", "80"))

ω = 2π
R_in, R_out = 0.2, 1.9
function disc(grid; symmetry = ())
    design = DesignRegion(
        grid,
        annulus_mask(grid, R_in, R_out);
        ε_max = 3,
        filter_radius = 0.1,
        projection = TanhProjection(8.0),
        symmetry,
    )
    CavityProblem(grid, design, point_source(grid, center(grid)), ω)
end

# Rings depend on r alone: a 1D problem
rings = disc(RadialGrid(R_out + 0.3; resolution = res))
p0 = 0.4 .+ 0.2rand(MersenneTwister(1), length(rings.design))
println("rings: ", optimize_binary(rings, p0; maxeval))

# Eight equal wedges, each its own mirror image: 1/16 of the disc is solved. The start has faint teeth, since from a random
# start the optimizer mostly finds rings again.
N = 8
grid = PolarGrid(R_out + 0.3; resolution = res, rotations = N)
gear = disc(grid; symmetry = (Symbol(:c, N), :mirror_y))
radii, angles = coordinates(grid)
faint_teeth = [2 + 0.4cos(N * φ) for r in radii, φ in angles]
p0 = density_from_permittivity(gear.design, faint_teeth)
println("gears: ", optimize_binary(gear, p0; maxeval))
