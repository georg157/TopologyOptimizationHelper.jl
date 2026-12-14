# `examples/` — runnable tutorials

↑ [Repository root](../README.md)

```bash
julia --project=examples -e 'using Pkg; Pkg.develop(path="."); Pkg.instantiate()'
julia --project=examples examples/cavity_1d.jl      # MAXEVAL=… to change the budget
julia --project=examples examples/cavity_2d.jl      # RESOLUTION=…, MAXEVAL=…
```

| file | shows |
|---|---|
| [`cavity_1d.jl`](cavity_1d.jl) | LDOS at ω as a warm start, then LDOS at Re ω₀ with Re ω₀ = ω (augmented Lagrangian), compared with the Fabry–Pérot reference |
| [`cavity_2d.jl`](cavity_2d.jl) | 2D E_z cavity with conic filter, β-continuation of the tanh projection, and a final β = ∞ sub-pixel-smoothed stage |

Both follow the setups of Optics Express 34(5), 7629. The scripts that reproduce the
paper's figures are in [`paper/`](../paper/README.md).
