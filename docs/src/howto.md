# How to ...

Each recipe stands on its own. They all start from

```@example howto
using TopologyOptimizationHelper
ω = 2π
grid = Grid((3.0, 3.0); resolution = 12)
region = box_mask(grid, (2.0, 2.0))
nothing # hide
```

## How to set the smallest feature size

Set `filter_radius`, in wavelengths. Features much smaller than it are blurred away.

```@example howto
coarse = DesignRegion(grid, region; ε_max = 6, filter_radius = 0.2, projection = TanhProjection(8.0))
nothing # hide
```

If the optimizer complains that it needs a filtered design, the radius is zero. A radius below one grid
spacing (here 1/12) has no effect.

## How to keep part of the region solid or empty

Pass a mask. Here a hole of radius 0.2 stays open around the emitter:

```@example howto
with_hole = DesignRegion(grid, region; ε_max = 6, filter_radius = 0.1, fixed_void = ball_mask(grid, 0.2))
length(with_hole), count(region)
```

`fixed_solid` does the opposite. Combine masks with `.&`, `.|` and `.!`.

## How to impose symmetry

```@example howto
symmetric = DesignRegion(grid, region; ε_max = 6, filter_radius = 0.1, symmetry = (:mirror_x, :mirror_y))
length(symmetric), count(region)
```

Use `:mirror_x`, `:mirror_y`, `:mirror_z`, `:c2` (half turn) or `:c4` (quarter turn). If the source has the
same symmetry, the solver works on a fraction of the box and every step is several times faster. If it
does not, you get a message and the full box is solved.

Symmetry is a choice, not free: for some problems the best cavity breaks it (see the second paper in
[About](about.md)).

## How to use another kind of wave

Build the wave, then pass it in place of the grid:

```@example howto
wave = TEHelmholtz(grid; ω_pml = ω)
design = DesignRegion(grid, region; ε_max = 6, filter_radius = 0.1, projection = TanhProjection(8.0))
problem = CavityProblem(wave, design, point_source(grid, center(grid)), ω)
nothing # hide
```

[`Maxwell3D`](@ref) (with [`dipole_source`](@ref)), [`AcousticHelmholtz`](@ref) and [`Elasticity2D`](@ref)
(with [`point_force`](@ref)) work the same way.

## How to know how much room is left

[`ldos_bound`](@ref) computes a value that no structure in the region can exceed. The material needs some
loss, or the limit is infinite:

```@example howto
small = DesignRegion(grid, box_mask(grid, (1.0, 1.0)); ε_max = 6 + 1e-2im)
limit, _ = ldos_bound(CavityProblem(grid, small, point_source(grid, center(grid)), ω))
limit
```

Compare it with `result.value`. A design far below the limit may still be the best there is, because the
limit is not always reachable.

## How to make it faster

1. Use symmetry, if the source allows it.
2. In 3D or on fine 2D grids, install Pardiso and load it. It replaces the solver and uses every core:

   ```
   using Pkg; Pkg.add("Pardiso")
   using TopologyOptimizationHelper; import Pardiso
   ```

3. Start on a coarse grid to explore, and run the final design on a fine one.

## How to continue a run

Pass the design you have as the start:

```@example howto
half = fill(0.5, length(design))
first_run = optimize_binary(problem, half; maxeval = 40)
second_run = optimize_binary(problem, first_run.p; maxeval = 40)
second_run.value >= 0.99 * first_run.value
```
