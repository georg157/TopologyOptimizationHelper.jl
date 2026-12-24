# CLAUDE.md — src/design/

↑ [src/CLAUDE.md](../CLAUDE.md) · ↓ [ssp/](ssp/CLAUDE.md) · human docs: [README.md](README.md)

From design variables `p` to the material `ε`, and gradients back. Read this before changing the filter,
the projection, symmetry of designs or anything that sizes a design vector.

## Context
- Entry file: `Design.jl`. Uses `grid/`. Used by `solve/condense.jl`, `optimize/` and `bounds/`.
- The chain is `p → x = Sp → ρ̃ = Wx → ρ̂ = P(ρ̃) → ε`. `design_vjp` applies it backwards by hand.
- Three lengths differ: `length(design)` (variables, one per orbit), `length(design.indices)` (design
  nodes) and `length(grid)` (length of ε).
- 3D vector fields need more than one ε per node: `edges.jl` gives ε on the edges and the tensor (⟨ε⟩ − 1/⟨1/ε⟩) n nᵀ.
  It is the 1D/2D rule plus a term that vanishes when the field runs along the surface. Keep the two in step: a
  change to the fill, radius, β or η in `_project` needs the same change in `_excess`.
- A projection is a type with a `_project` method returning the value and two derivatives per pixel.

## Rules
- `DesignRegion` maps `p` (one variable per symmetry orbit) through `S` and then `W`. Code that
  needs per-node values must go through `S` (`length(design) ≠ count(mask)` with symmetry).
- `filter_radius` belongs to the user. Never change it, scale it or tie it to the resolution inside the
  optimizer without being asked: it is the feature size their process can make.
- The filter is normalized over nodes inside the design only, so it neither wraps around the box nor
  mixes in fixed regions. (Wrapping was a bug in the paper code.)

## Tests that guard this
`test/test_design.jl` (filter, symmetry, fixed regions), and in
`test/test_gradients.jl` every projection with and without a filter, in 1D and 2D.

## Common changes
- **New projection:** subtype `AbstractProjection`, define `_project`, add it to the projection × filter
  gradient test.
- **New step in the chain:** change `permittivity`, `design_vjp`, `edge_material` and `edge_material_vjp` together, in one commit.
