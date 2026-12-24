# `design/`: from design variables to material

↑ [`src/`](../README.md) · ↓ [`ssp/`](ssp/README.md)

This layer maps the design variables `p ∈ [0, 1]ⁿ` to the material `ε`, and gradients with respect to `ε` back to
`p`. The design region is the part of the grid that `p` controls.

## The map

Optimizing `ε` node by node produces features one node wide, such as checkerboards, which are
artifacts of the discretization, and intermediate materials that cannot be fabricated. A filter and a projection
suppress both:

```
p ──symmetry──▶ Sp ──filter──▶ ρ̃ ──projection──▶ ρ̂ ──interpolation──▶ ε
  copy to the       blur over      push toward      ε_min + (ε_max − ε_min) ρ̂
  mirror images     filter_radius  0 or 1
```

- **Filter.** A conic average over `filter_radius`, which suppresses much smaller features. Choose the radius
  from the resolution of the fabrication process.
- **Projection.** `TanhProjection(β)` is a smoothed step at ½. β = 1 is close to the identity and β = 8 is the usual
  start. The exact step, β = ∞, has zero gradient almost everywhere; [`ssp/`](ssp/README.md) handles that case.

References for both are in the [Algorithms](../../docs/src/algorithms.md) page of the manual.

## Example

```julia
using Uriel

grid = Grid((4.0, 4.0); resolution = 20)
design = DesignRegion(
    grid,
    box_mask(grid, (3.0, 3.0));
    ε_min = 1,
    ε_max = 6 + 1e-4im,                       # the imaginary part is loss
    filter_radius = 0.1,
    projection = TanhProjection(8.0),
    symmetry = (:mirror_x, :mirror_y),        # also :mirror_z, :c2, :c3, …
    fixed_void = ball_mask(grid, 0.2),        # keep a hole around the source
)
p = fill(0.5, length(design))                 # one variable per orbit, not per pixel
ε = permittivity(design, p)                   # the material on every node of the grid
```

## Files

| file | contents |
|---|---|
| [`Design.jl`](Design.jl) | the module, its imports and exports |
| [`region.jl`](region.jl) | `DesignRegion`: the whole map, its derivative, fixed solid and void regions |
| [`surface_average.jl`](surface_average.jl) | the average in pixels cut by a surface, for fields that cross it |
| [`filter.jl`](filter.jl) | the conic filter, which sets the length scale |
| [`projection.jl`](projection.jl) | `TanhProjection`, from gray toward binary |
| [`ssp/`](ssp/README.md) | subpixel-smoothed projection, for exactly binary designs |
