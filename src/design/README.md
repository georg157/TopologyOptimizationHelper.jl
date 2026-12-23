# `design/` — the part being optimized

↑ [`src/`](../README.md) · ↓ [`ssp/`](ssp/README.md)

The optimizer works on numbers `p` between 0 and 1; the wave sees a material `ε`. This layer turns one
into the other, and turns a gradient with respect to `ε` back into one with respect to `p`.

(`grid/` is the whole box. A design region is the part of it that may change.)

## Why not use one number per pixel directly?

Then the best design is often a checkerboard: features one pixel wide, which cannot be made and only
work because the grid is too coarse to see that. Gray pixels (half air, half dielectric) cannot be made
either. So `p` passes through steps that rule both out:

```
p ──symmetry──▶ x ──filter──▶ ρ̃ ──projection──▶ ρ̂ ──interpolation──▶ ε
  copy to the      blur over      push toward      ε_min + (ε_max − ε_min) ρ̂
  mirror images    filter_radius  0 or 1
```

- **Filter.** Each pixel becomes a weighted average over `filter_radius`, so nothing much smaller
  survives. You set the radius, from what your process can make.
- **Projection.** `TanhProjection(β)` is a smooth step at ½. β = 1 changes little; β = 8, the usual
  start, is firmly toward 0 or 1; larger is sharper. A perfect step has no gradient, which is the
  problem [`ssp/`](ssp/README.md) solves.

## Example

```julia
using TopologyOptimizationHelper

grid = Grid((4.0, 4.0); resolution = 20)
design = DesignRegion(
    grid,
    box_mask(grid, (3.0, 3.0));
    ε_min = 1,
    ε_max = 6 + 1e-4im,                       # the imaginary part is loss
    filter_radius = 0.1,
    projection = TanhProjection(8.0),
    symmetry = (:mirror_x, :mirror_y),        # also :mirror_z, :c2, :c4
    fixed_void = ball_mask(grid, 0.2),        # keep a hole around the emitter
)
p = fill(0.5, length(design))                 # one variable per orbit, not per pixel
ε = permittivity(design, p)                   # the material on every node of the grid
```

## Files

| file | contents |
|---|---|
| [`Design.jl`](Design.jl) | the module: what it uses and offers |
| [`region.jl`](region.jl) | `DesignRegion`: the whole map, its derivative, fixed solid and void regions |
| [`filter.jl`](filter.jl) | the conic filter, which sets the smallest feature size |
| [`projection.jl`](projection.jl) | `TanhProjection`, from gray toward binary |
| [`ssp/`](ssp/README.md) | subpixel-smoothed projection, for exactly binary designs |
| [`transfer.jl`](transfer.jl) | move a design to another grid |
