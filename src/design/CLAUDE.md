# CLAUDE.md — src/design/

↑ [src/CLAUDE.md](../CLAUDE.md) · ↓ [ssp/](ssp/CLAUDE.md) · human docs: [README.md](README.md)

From design variables `p` to the material `ε`, and gradients back. Read this before changing the filter,
the projection, symmetry of designs or anything that sizes a design vector.

## Context
- Entry file: `Design.jl`. Uses `grid/`. Used by `solve/condense.jl`, `optimize/` and `bounds/`.
- The chain is `p → x = Sp → ρ̃ = Wx → ρ̂ = P(ρ̃) → ε`. `design_vjp` applies it backwards by hand.
- Three lengths differ: `length(design)` (variables, one per orbit), `length(design.indices)` (design
  nodes) and `length(grid)` (length of ε).
- A field that crosses surfaces needs more than one ε per node: `surface_average.jl` gives the tensor
  ⟨a⟩ − (⟨a⟩ − 1/⟨1/a⟩) n nᵀ of the wave equation's coefficient a(ε), in 1D, 2D and 3D (`Maxwell3D`, `TEHelmholtz`,
  `AcousticHelmholtz`), and the elastic version for `Elasticity2D`. For E_z the second term vanishes and `permittivity` is all there is. Both come from
  `_mean_and_excess`: a density is the mean of a(ρ) = ρ.
- `permittivity` and `design_vjp` filter and project one pixel per orbit: `F` and `G_orbits` map orbit values to orbit values
  (`_on_orbits`), and `S` copies the result to all design nodes. The full filter `W` is never formed: it obeys `W S = S F`, so
  `S' W' = F' S'`. `G` acts on all design nodes, for `surface_average`, which needs the components of ∇ρ̃.
- `_projected`, `_surface` and `_surface_elastic` keep their result for the last `p` (`_remembered`), since an evaluation needs it for the
  material and for each gradient. Never write to what they return.
- A projection is a type with a `_project` method returning the value and two derivatives per pixel. One that sees the surface defines
  `_mean_and_excess` and gets `_project` from it.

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
- **New step in the chain:** change `permittivity`, `design_vjp`, `surface_average`, `surface_average_elastic` and their VJPs together, in one commit.
