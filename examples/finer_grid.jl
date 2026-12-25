# Finish a design on a finer grid: optimize, move the design to twice the resolution, optimize a little more.
#
#   julia --project=examples examples/finer_grid.jl           # MAXEVAL=…, RESOLUTION=…
#
# A cavity with a high Q is tuned to its grid. On a finer one the same design can lose most of its LDOS, and 30 to 100
# more pole solves bring most of it back. Quote the LDOS and Q of that last run.
#
# A 3D body of rotation, ε ∈ {1, 12}, 1.2λ wide and high, with a vertical dipole in a small hole at its center (Maxwell).

using Uriel, Random
using Uriel.Design: density_from_permittivity
using Uriel.Design.SSP: SubpixelProjection
using Uriel.Grids: coordinates
maxeval = parse(Int, get(ENV, "MAXEVAL", "600"))
res = parse(Int, get(ENV, "RESOLUTION", "60"))

ω = 2π
R, H = 0.6, 1.2
make_grid(res) = CylindricalGrid(R + 0.3, H + 0.6; resolution = res)
function make_design(grid; options...)
    region = cylinder_mask(grid, R, H) .& .!ball_mask(grid, 0.1)         # no material next to the dipole
    DesignRegion(grid, region; ε_max = 12, symmetry = :mirror_z, options...)
end
function cavity(grid; projection)
    wave = Maxwell3D(grid; ω_pml = ω, azimuthal_order = 0)
    design = make_design(grid; filter_radius = 0.1, projection)
    CavityProblem(wave, design, dipole_source(wave, center(grid), 3), ω)
end

# The design variables `p` of one grid on another: each new node takes the value of the nearest old one. The filter,
# whose radius is the same on both grids, smooths the steps.
function move(p, old_grid, new_grid)
    values = reshape(permittivity(make_design(old_grid), p), size(old_grid))       # p as a map: no filter, no projection
    nearest =
        [[argmin(abs.(old .- x)) for x in new] for (old, new) in zip(coordinates(old_grid), coordinates(new_grid))]
    density_from_permittivity(make_design(new_grid), values[nearest...])
end

grid, fine_grid = make_grid(res), make_grid(2res)
coarse = cavity(grid; projection = TanhProjection(8.0))
p0 = 0.3 .+ 0.4rand(MersenneTwister(1), length(coarse.design))
result = optimize_binary(coarse, p0; maxeval)
println("resolution $res: ", result)

# The design is binary already, so the last steps keep it binary (β = ∞) and need no ramp
fine = cavity(fine_grid; projection = SubpixelProjection(Inf))
p = move(result.p, grid, fine_grid)
println("moved to $(2res): ", optimize_gray(fine, p; maxeval = 1))
for steps in (30, 100)
    println("$steps more pole solves: ", optimize_gray(fine, p; maxeval = min(steps, maxeval)))
end
