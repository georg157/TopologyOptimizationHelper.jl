# `ext/`: optional package extensions

↑ [Repository root](../README.md)

Loaded automatically when the extra package is loaded; the core never depends on them.

| file | loaded by | what it adds |
|---|---|---|
| [`TopologyOptimizationHelperPardisoExt.jl`](TopologyOptimizationHelperPardisoExt.jl) | `import Pardiso` | MKL Pardiso's complex-symmetric LDLᵀ for every factorization. Selected on load on multi-core machines; `set_linear_solver!` changes the choice |

```julia
using TopologyOptimizationHelper; import Pardiso
set_linear_solver!(:pardiso; threads = 4)    # set_linear_solver!(:umfpack) to go back
```

Measured on 2D problems (one optimization, 4 threads): factorizations 6× faster than
UMFPACK at 22 500 and 90 000 unknowns, and whole `optimize_gray` runs at res 30 about 3×
faster. Single-threaded Pardiso is slower than UMFPACK (its solves are slower), so use
it with several threads, one optimization at a time.
