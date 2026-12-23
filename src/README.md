# `src/` — package source

↑ [Repository root](../README.md)

The package is six layers, each answering one question and each in its own folder. Read them in order:
a layer uses only the ones above it, so nothing you have not met yet is needed to follow it.

Each folder is a Julia module. Its first file, named after the module (`Grids.jl`, `Waves.jl`, ...),
lists what the layer takes from others and what it offers. Because a module can only use modules loaded
before it, a cycle between layers is not just discouraged: it does not load.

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

## Where do I look?

| I want to ... | go to |
|---|---|
| change the shape of the design region, or the source | [`grid/`](grid/README.md) |
| optimize a different kind of wave | [`waves/`](waves/README.md), "How to add a wave type" |
| control feature size, symmetry or fixed parts | [`design/`](design/README.md) |
| know the LDOS or Q of a structure I already have | [`solve/`](solve/README.md) |
| understand or change the search | [`optimize/`](optimize/README.md) |
| know how much better a design could get | [`bounds/`](bounds/README.md) |

## Internal names

Scripts need only the 25 exported names. Everything else is reachable through its layer:

```julia
using TopologyOptimizationHelper
using TopologyOptimizationHelper.Solve: source_pole
using TopologyOptimizationHelper.Optimize: PoleObjective, retract
```

Names starting with an underscore are private to the package and may change at any time.
