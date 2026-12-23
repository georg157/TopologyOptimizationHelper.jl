# `src/` — package source

↑ [Repository root](../README.md)

One folder per layer. A layer uses only the ones above it, so there are no cycles; each folder is a
Julia module whose first file (`Grids.jl`, `Waves.jl`, ...) lists what it uses and what it offers.

| folder | question it answers |
|---|---|
| [`grid/`](grid/README.md) | where: the simulation box |
| [`waves/`](waves/README.md) | which wave: light, sound or vibration |
| [`design/`](design/README.md) | what may change: from design variables to material, with [`ssp/`](design/ssp/README.md) for binary designs |
| [`solve/`](solve/README.md) | how good is this structure: LDOS, resonance, gradients |
| [`optimize/`](optimize/README.md) | which structure is best |
| [`bounds/`](bounds/README.md) | how good could any structure be |

[`TopologyOptimizationHelper.jl`](TopologyOptimizationHelper.jl) loads the layers in this order and
exports the names a script needs.

## Data flow

```
p ──design/──▶ ε ──waves/──▶ A(ω) = K − ω²M(ε) ──solve/──▶ LDOS, ω₀, Q
◀── gradient in p ◀──────── complex gradient in ε ◀────────┘
          optimize/ repeats this until the design stops improving
```
