# `examples/` — runnable tutorials

↑ [Repository root](../README.md)

```bash
julia --project=examples -e 'using Pkg; Pkg.develop(path="."); Pkg.instantiate()'
julia --project=examples examples/cavity_1d.jl      # MAXEVAL=… to change the budget
julia --project=examples examples/cavity_2d.jl      # RESOLUTION=…, MAXEVAL=…
julia --project=examples -t 4 examples/emitter_2d.jl   # STARTS=…, MAXEVAL=…
```

| file | shows |
|---|---|
| [`cavity_1d.jl`](cavity_1d.jl) | LDOS at ω as a warm start, then LDOS at Re ω₀ with Re ω₀ = ω (augmented Lagrangian), compared with the Fabry–Pérot reference |
| [`cavity_2d.jl`](cavity_2d.jl) | 2D E_z cavity with conic filter, mirror symmetry, β-continuation of the tanh projection, and a final β = ∞ sub-pixel-smoothed stage |
| [`emitter_2d.jl`](emitter_2d.jl) | embedded emitter with C2v symmetry: plain constrained optimization vs. `bandwidth_continuation` (a broad-window bandwidth-averaged LDOS stage, then the constrained objective), threaded over several starts |

`cavity_1d.jl` and `cavity_2d.jl` follow the setups of Optics Express 34(5), 7629. `emitter_2d.jl` uses the
bandwidth-averaged LDOS of Liang & Johnson, Opt. Express 21, 30812 (2013). The scripts that reproduce the
paper's figures are in [`paper/`](../paper/README.md).
