# `grid/`: the computational domain

↑ [`src/`](../README.md)

Nodes, masks, point sources and the action of grid symmetries. This layer contains no wave equation and no
material.

## Conventions

- **Grid.** Evenly spaced nodes, unless there is a fine box. `Grid((Lx, Ly); resolution)` puts `resolution` nodes per unit length;
  with ω = 2π, one unit is one vacuum wavelength. Field arrays have `size(grid)`, x running fastest.
- **Fine box.** `Grid(L; resolution, fine_box = 1.0)` keeps this spacing in a box around the center and lets it grow outside, up to
  `coarsening` times. The design must lie in the box. It saves most in 3D.
- **Polar coordinates.** `PolarGrid(R)` is a disc with axes `(r, φ)`; `RadialGrid(R)` keeps `r` only, for circularly symmetric designs.
  Masks, sources and symmetries work as on a square, with points given as `(r, φ)`.
- **Cylindrical coordinates.** `CylindricalGrid(R, H)` has axes `(r, z)`, for 3D structures that are circularly symmetric around z. `Maxwell3D`
  on it costs as much as a 2D problem.
- **Coordinates of your own.** `Grid(map, L; edges)` takes a formula from coordinates to points in space. The axes must cross at right angles.
- **PML.** A perfectly matched layer of thickness `dpml` surrounds the domain. It is added outside the size
  given to `Grid`.
- **Mask.** A Boolean array of `size(grid)` that selects nodes. Masks combine with `.&` and `.|`.
- **Symmetry.** A mirror (`:mirror_x`, …), a rotation by 1/N of a turn (`:c2`, `:c3`, …) or any orthogonal matrix, about the center. The
  grid must map onto itself: a square one does under `:c2` and `:c4`, `PolarGrid(R; rotations = N)` under `:cN`.
- **Orbit.** The set of nodes that a mirror or rotation maps onto each other. A symmetric design has one
  variable per orbit.

## Example

```julia
using Uriel

grid = Grid((4.0, 4.0); resolution = 20)     # 4 × 4 wavelengths, plus 0.5 of PML on each side
size(grid)                                   # (100, 100): the PML is included
ring = annulus_mask(grid, 0.5, 1.0)          # nodes 0.5 to 1 from the center
square = box_mask(grid, (3.0, 3.0))
region = square .& .!ring                    # the square with a ring cut out
source = point_source(grid, center(grid))    # a vector, one entry per node
```

A source between two nodes is shared among its neighbors, so a centered source stays symmetric
whether the number of nodes is even or odd.

## Files

| file | contents |
|---|---|
| [`Grids.jl`](Grids.jl) | the module and its exports |
| [`grid.jl`](grid.jl) | `Grid` in 1D, 2D or 3D, `PolarGrid`, `RadialGrid`, `CylindricalGrid`, coordinates, neighbors, distance to the PML |
| [`coordinates.jl`](coordinates.jl) | `Grid(map, L)`: step lengths and checks for coordinates given by a formula |
| [`masks.jl`](masks.jl) | boxes, balls, rings and cylinders as sets of nodes |
| [`sources.jl`](sources.jl) | `point_source` |
| [`symmetry.jl`](symmetry.jl) | where a node goes under a mirror or rotation; maps that copy one value to a whole orbit |
