# `grid/` — the simulation box

↑ [`src/`](../README.md)

Where things are: the nodes of the grid, its absorbing boundary (PML), and which nodes a shape
covers. Nothing here knows about waves or materials.

| file | contents |
|---|---|
| [`Grids.jl`](Grids.jl) | the module: what it offers |
| [`grid.jl`](grid.jl) | `Grid` in 1D, 2D or 3D, coordinates, distance to the PML |
| [`masks.jl`](masks.jl) | boxes, balls, rings and the PML as sets of nodes |
| [`sources.jl`](sources.jl) | `point_source` |
| [`symmetry.jl`](symmetry.jl) | where a node goes under a mirror or rotation; maps that copy one value to a whole orbit |
