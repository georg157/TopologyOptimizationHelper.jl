# `design/` — the part being optimized

↑ [`src/`](../README.md)

How the design variables `p ∈ [0,1]ⁿ` become the material `ε`, and how a gradient with respect to
`ε` comes back to `p`. (`grid/` is the whole box; a design region is the part of it that may change.)

```
p ──symmetry──▶ x ──filter──▶ ρ̃ ──projection──▶ ρ̂ ──interpolation──▶ ε
```

| file | contents |
|---|---|
| [`Design.jl`](Design.jl) | the module: what it uses and offers |
| [`region.jl`](region.jl) | `DesignRegion`: the whole map, its derivative, fixed solid and void regions |
| [`filter.jl`](filter.jl) | the conic filter, which sets the smallest feature size |
| [`projection.jl`](projection.jl) | `TanhProjection`, from gray toward binary |
| [`ssp/`](ssp/README.md) | subpixel-smoothed projection, for exactly binary designs |
| [`transfer.jl`](transfer.jl) | move a design to another grid |
| [`references.jl`](references.jl) | the quarter-wave Fabry–Pérot cavity |
