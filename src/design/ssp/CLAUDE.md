# CLAUDE.md — src/design/ssp/

↑ [design/CLAUDE.md](../CLAUDE.md) · human docs: [README.md](README.md)

- `SubpixelProjection` implements `_project` and `uses_spatial_gradient` from `../projection.jl`; the
  design region knows no other detail of it.
- At β = ∞ only pixels cut by an interface have a gradient, so the design must be filtered.
