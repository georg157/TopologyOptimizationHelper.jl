# Common tasks

Each section is independent and starts from

```@example howto
using TopologyOptimizationHelper
ω = 2π
grid = Grid((3.0, 3.0); resolution = 12)
region = box_mask(grid, (2.0, 2.0))
nothing # hide
```

## Length scale

`filter_radius` is the radius of the [conic filter](../algorithms.md#Filter-and-projection), in the length unit of the grid. Features
much smaller than it are suppressed.

```@example howto
coarse = DesignRegion(grid, region; ε_max = 6, filter_radius = 0.2, projection = TanhProjection(8.0))
nothing # hide
```

`optimize_binary` throws an error if the radius is zero. A radius below one grid spacing (here 1/12) has no effect.

## Fixed solid and void regions

`fixed_void` and `fixed_solid` take masks. Here a hole of radius 0.2 is kept around the source:

```@example howto
with_hole = DesignRegion(grid, region; ε_max = 6, filter_radius = 0.1, fixed_void = ball_mask(grid, 0.2))
length(with_hole), count(region)
```

Masks combine with `.&`, `.|` and `.!`.

## Symmetry

```@example howto
symmetric = DesignRegion(grid, region; ε_max = 6, filter_radius = 0.1, symmetry = (:mirror_x, :mirror_y))
length(symmetric), count(region)
```

The options are `:mirror_x`, `:mirror_y`, `:mirror_z`, `:c2` and `:c4`. If the source has a definite parity under them, the
[reduced problem](../algorithms.md#Symmetry-reduction) is solved and each evaluation is several times faster. Otherwise a message says
that the full grid is used.

For some problems the best cavity breaks the symmetry; see the [Gearbox cavities](../citing.md#Related-work) paper.

## Other wave equations

Construct the wave equation and pass it in place of the grid:

```@example howto
wave = TEHelmholtz(grid; ω_pml = ω)
design = DesignRegion(grid, region; ε_max = 6, filter_radius = 0.1, projection = TanhProjection(8.0))
problem = CavityProblem(wave, design, point_source(grid, center(grid)), ω)
nothing # hide
```

[`Maxwell3D`](@ref) (with [`dipole_source`](@ref)), [`AcousticHelmholtz`](@ref) and [`Elasticity2D`](@ref)
(with [`point_force`](@ref)) work the same way. A point source in `TEHelmholtz` is a magnetic dipole, and in `AcousticHelmholtz` a
monopole.

## Upper bounds

[`ldos_bound`](@ref) computes a value that no structure in the region can exceed. At a single frequency it is finite only for a
lossy material:

```@example howto
small = DesignRegion(grid, box_mask(grid, (1.0, 1.0)); ε_max = 6 + 1e-2im)
limit, _ = ldos_bound(CavityProblem(grid, small, point_source(grid, center(grid)), ω))
limit
```

Compare it with `result.value`. The bound is not necessarily attainable, so a design far below it can still be optimal. See
[`ldos_bound`](../algorithms.md#ldos_bound) for measured gaps.

## Performance

1. Use symmetry if the source allows it.
2. In 3D or on fine 2D grids, load Pardiso, which replaces UMFPACK and uses every core:

   ```julia
   using Pkg; Pkg.add("Pardiso")
   using TopologyOptimizationHelper; import Pardiso
   ```

## Restarting

Pass the design variables of an earlier result as the start:

```@example howto
half = fill(0.5, length(design))
first_run = optimize_binary(problem, half; maxeval = 40)
second_run = optimize_binary(problem, first_run.p; maxeval = 40)
second_run.value >= 0.99 * first_run.value
```
