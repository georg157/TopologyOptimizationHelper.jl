# `src/`: package source

↑ [Repository root](../README.md)

The package has six layers, one folder each. A layer uses only the ones above it in this table.

| folder | contents |
|---|---|
| [`grid/`](grid/README.md) | the computational domain: nodes, masks, sources, symmetry |
| [`waves/`](waves/README.md) | the discretized wave equations, `K(ε)` and `M(ε)` |
| [`design/`](design/README.md) | the map from design variables to material, with [`ssp/`](design/ssp/README.md) for binary designs |
| [`solve/`](solve/README.md) | LDOS, resonances and gradients of one structure |
| [`optimize/`](optimize/README.md) | the objective and the optimizers |
| [`bounds/`](bounds/README.md) | upper bounds on the LDOS of any structure |

Each folder is a Julia module. Its first file, named after the module (`Grids.jl`, `Waves.jl`, ...),
lists what the layer imports and exports. A module can only use modules loaded before it, so a cycle
between layers does not load.

[`Uriel.jl`](Uriel.jl) loads the layers in this order and
exports the names a script needs. [`precompile.jl`](precompile.jl) then runs small problems, so that the package is compiled when it
is installed and not at the first call.

## Data flow

```
p ──design/──▶ ε ──waves/──▶ A(ω) = K − ω²M(ε) ──solve/──▶ LDOS, ω₀, Q
◀── gradient in p ◀──────── complex gradient in ε ◀────────┘
          optimize/ repeats this until the design stops improving
```

## Where to make a change

| to | see |
|---|---|
| change the shape of the design region, or the source | [`grid/`](grid/README.md) |
| add a wave equation | [`waves/`](waves/README.md), "Adding a wave equation" |
| control feature size, symmetry or fixed parts | [`design/`](design/README.md) |
| compute the LDOS or Q of a given structure | [`solve/`](solve/README.md) |
| change the optimization algorithm | [`optimize/`](optimize/README.md) |
| bound the LDOS from above | [`bounds/`](bounds/README.md) |

## Internal names

Scripts need only the 25 exported names. Everything else is reachable through its layer:

```julia
using Uriel
using Uriel.Solve: source_pole
using Uriel.Optimize: PoleObjective, retract
```

Names starting with an underscore are private to the package and may change at any time.
