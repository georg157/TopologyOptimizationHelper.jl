# CLAUDE.md — src/design/

↑ [src/CLAUDE.md](../CLAUDE.md) · ↓ [ssp/](ssp/CLAUDE.md) · human docs: [README.md](README.md)

- `DesignRegion` maps `p` (one variable per symmetry orbit) through `S` and then `W`. Code that
  needs per-node values must go through `S` (`length(design) ≠ count(mask)` with symmetry).
