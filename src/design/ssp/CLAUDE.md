# CLAUDE.md — src/design/ssp/

↑ [design/CLAUDE.md](../CLAUDE.md) · human docs: [README.md](README.md)

Subpixel-smoothed projection: what keeps an exactly binary design differentiable. Read this before touching
`radius_factor`, the fill polynomial or anything about β = ∞.

## Context
- Entry file: `SSP.jl`, a module inside `Design`. Uses the projection interface and `grid/`.
- For each pixel: the distance to the interface is `d = (η − ρ̃)/|∇ρ̃|`. Within `R = radius_factor · h` the
  pixel mixes the values on both sides by a fill factor, a quintic in `d/R`; outside, it is a plain
  threshold.
- `radius_factor` is in pixels and is numerical. The density filter's radius is physical and separate.

## Rules
- `SubpixelProjection` implements `_mean_and_excess` and `uses_spatial_gradient` from `../projection.jl`; the
  design region knows no other detail of it.
- At β = ∞ only pixels cut by an interface have a gradient, so the design must be filtered.
- Value and both derivatives are computed together in `_mean_and_excess`. Change all three or none.

## Tests that guard this
`test/test_gradients.jl`: finite differences at finite β and at β = ∞. `test/test_optimize.jl`:
`optimize_binary` returns a design that is binary away from interfaces.

## Common changes
- **Different smoothing:** keep the fill factor monotone with zero slope at `|d| = R`, or the objective
  gets kinks that stop L-BFGS.
