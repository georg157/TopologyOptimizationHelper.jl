# `grid/` — the simulation box

↑ [`src/`](../README.md)

Everything about *where*: the points the wave is computed on, which points a shape covers, and where
the source sits. This layer knows nothing about waves or materials, so every other layer can use it.

## Ideas to know

- **Grid.** Evenly spaced nodes. `Grid((Lx, Ly); resolution)` puts `resolution` nodes per unit length;
  with ω = 2π, one unit is one vacuum wavelength. Field arrays have `size(grid)`, x running fastest.
- **PML.** Real cavities leak into open space. A *perfectly matched layer* around the box absorbs what
  arrives, so it acts as if space went on. Its thickness `dpml` is added outside the size you ask for.
- **Mask.** A true/false array saying which nodes are in a shape. Masks combine with `.&` and `.|`.
- **Orbit.** Under a mirror or rotation, the nodes that map onto each other. A symmetric design needs
  one variable per orbit instead of one per node.

## Example

```julia
using TopologyOptimizationHelper

grid = Grid((4.0, 4.0); resolution = 20)     # 4 × 4 wavelengths, plus 0.5 of PML on each side
size(grid)                                   # (100, 100): the PML is included
ring = annulus_mask(grid, 0.5, 1.0)          # nodes 0.5 to 1 from the centre
square = box_mask(grid, (3.0, 3.0))
region = square .& .!ring                    # the square with a ring cut out
source = point_source(grid, center(grid))    # a vector, one entry per node
```

A source between two nodes is shared among its neighbours, so a centred source stays symmetric
whether the number of nodes is even or odd.

## Files

| file | contents |
|---|---|
| [`Grids.jl`](Grids.jl) | the module: what it offers |
| [`grid.jl`](grid.jl) | `Grid` in 1D, 2D or 3D, coordinates, distance to the PML |
| [`masks.jl`](masks.jl) | boxes, balls, rings and the PML as sets of nodes |
| [`sources.jl`](sources.jl) | `point_source` |
| [`symmetry.jl`](symmetry.jl) | where a node goes under a mirror or rotation; maps that copy one value to a whole orbit |
