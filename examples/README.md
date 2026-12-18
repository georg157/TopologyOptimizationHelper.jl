# `examples/` — runnable tutorials

↑ [Repository root](../README.md)

```bash
julia --project=examples -e 'using Pkg; Pkg.develop(path="."); Pkg.instantiate()'
julia --project=examples examples/cavity_1d.jl      # MAXEVAL=… to change the budget
julia --project=examples examples/cavity_2d.jl      # RESOLUTION=…, MAXEVAL=…
```

| file | shows |
|---|---|
| [`cavity_1d.jl`](cavity_1d.jl) | `optimize_grey`: climb until the resonance reaches ω, then follow the ridge Re ω̂₀ = ω; compared with the Fabry–Pérot reference |
| [`cavity_2d.jl`](cavity_2d.jl) | `optimize_binary`: 2D E_z cavity with conic filter and mirror symmetry, alternating gray (tanh) and exactly binary (β = ∞, sub-pixel-smoothed) stages |

Both follow the setups of Optics Express 34(5), 7629. The scripts that reproduce the paper's figures with the
paper's algorithm are on the `master` branch and at tag `paper-v1`.
