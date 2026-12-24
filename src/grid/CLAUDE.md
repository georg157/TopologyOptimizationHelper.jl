# CLAUDE.md — src/grid/

↑ [src/CLAUDE.md](../CLAUDE.md) · human docs: [README.md](README.md)

The simulation box: nodes, masks, point sources and grid symmetries. Read this before touching
coordinates, sizes or anything indexed by node.

## Context
- Entry file: `Grids.jl`. Uses nothing else in the package; every other layer uses it.
- `Grid.L` is the size *without* the PML; `size(grid)` counts nodes *with* it. Coordinates are shifted
  by `-dpml`, so the physical region is about `[0, L]`.
- Nodes are interior points: `h = (L + 2dpml) / (n + 1)`, walls at both ends hold the field at zero.
- `edges` says what bounds each axis, `scales` gives the lengths of a unit step along the axes at a point (the metric), `position` the point
  in the plane or in space. `coordinates.jl` derives both from a user's map; the presets give them by hand, which is faster and exact. `pml` is the
  PML's thickness in each coordinate. A `:center` axis such as `r` starts half a spacing from 0, so no node sits at the singular point. Ask `_neighbor`, `_last_links` and
  `_positions` instead of computing with `n` and `h`: the angle wraps around and links are not `n + 1` there.
- With a `fine_box` the spacing varies and `h` is the one in the box: ask `_from_wall`, `_link_length` and `_cell_width` for the rest. The
  design lies in the box (checked in `DesignRegion`), so everything on design nodes may use `h`. The wave-speed correction uses it everywhere:
  a value per node changed Q by about 1% at most.
- Arrays run x fastest; `vec` gives the ordering all matrices use.

## Rules
- A node on the edge of a mask is outside, with a margin for round-off (`_margin`): otherwise a mask can lose its symmetry.
- A symmetry is an orthogonal matrix about the center (`_symmetry_matrix`), and nothing else. Where nodes, links and vector components go,
  and with which sign, follows from it in `_images`. Do not add rules per grid or per wave: a grid gives its `position`s, a wave its
  `_unknowns` (`src/waves/`).
- Nodes match the published code exactly (`n = round((L + 2dpml) * resolution)`): keep it that way.
- `point_source` shares its amplitude among neighboring nodes and is not divided by the cell volume
  (as in the published code). Changing either changes every raw LDOS value; only enhancements would survive.

## Tests that guard this
`test/test_grid.jl` (sizes, coordinates, masks, sources), `test/test_polar.jl`
(polar and radial grids), `test/test_cylindrical.jl`, `test/test_coordinates.jl` (maps of the user), `test/test_fine_box.jl` (uneven spacing), `test/test_design.jl` (symmetry orbits),
`test/test_physics.jl` (operators equal the published code, which pins the node layout).

## Common changes
- **New preset grid:** one call of `_grid` in `grid.jl` with the position and the step lengths. Compare it with `Grid(map, L)` in a test.
- **New mask:** add it to `masks.jl` with a docstring, export it in `Grids.jl` and the main module, and
  test a node just inside and just outside.
- **New name for a symmetry:** give its matrix in `_symmetry_matrix`. Users can also pass the matrix itself. Test it in
  `test/test_symmetry_reduction.jl`.
