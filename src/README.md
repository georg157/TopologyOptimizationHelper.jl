# `src/` — package source

↑ [Repository root](../README.md)

| file | contents |
|---|---|
| [`TopologyOptimizationHelper.jl`](TopologyOptimizationHelper.jl) | module, imports, includes |
| [`physics.jl`](physics.jl) | `Maxwell1d`, `Maxwell2d`: A(ω) = ∇² (with PML) − ω²ε, finite differences |
| [`design.jl`](design.jl) | density filter (`conic_filter`, `filter_grid`, FFT convolution), `threshold`, `my_smoother` (subpixel smoothing) |
| [`solve.jl`](solve.jl) | `∇_ε_LDOS`, `∇_ω_LDOS`, `Arnoldi_eig`, `Eigengradient`, `Improved_∇_ε_LDOS` (LDOS at Re ω₀ and its gradient), helpers |
| [`optimize.jl`](optimize.jl) | `LDOS_Optimize`, `mod_LDOS_Optimize` (1D); `LDOS_Optimize2d`, `mod_LDOS_Optimize2d`, log-scaled and smoothed variants (2D); all with NLopt CCSAQ |
| [`references.jl`](references.jl) | `Fabry_Perot_epsilon`: the quarter-wave reference cavity |

Files depend on each other only downward: physics ← solve ← optimize, design ← optimize.
