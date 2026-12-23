# `examples/` — runnable tutorials

↑ [Repository root](../README.md)

One short script per kind of cavity. Each builds a box, a region that may change and a source, then runs
the optimizer from random noise and prints the result. Start with `cavity_2d.jl`: it is the closest to a
real design. Copy one and change the numbers to make your own.

```bash
julia cli.jl example cavity_2d
RESOLUTION=30 MAXEVAL=1000 julia cli.jl example cavity_2d      # finer grid, larger budget
```

A result line reads `CavityResult(value=…, ω₀=…, Q=…, … evals, …)`: the LDOS enhancement, the complex
resonance frequency (its real part should be the target, 2π), the quality factor, the budget used, and why
the run stopped. `MAXEVAL_REACHED` is normal: more budget usually gives a better design.


| file | shows |
|---|---|
| [`cavity_1d.jl`](cavity_1d.jl) | `optimize_gray`: climb until the resonance reaches ω, then follow the ridge Re ω̂₀ = ω; compared with the Fabry–Pérot reference |
| [`cavity_2d.jl`](cavity_2d.jl) | `optimize_binary`: 2D E_z cavity with conic filter and mirror symmetry, ramped from gray (tanh) to exactly binary (β = ∞, sub-pixel-smoothed) |
| [`cavity_3d.jl`](cavity_3d.jl) | `optimize_binary` in 3D: scalar Helmholtz cavity in a cube, three mirror symmetries (1/8 of the grid); 1 minute at the default resolution |
| [`maxwell_3d.jl`](maxwell_3d.jl) | `optimize_binary` with the full vector Maxwell equations (`Maxwell3D`, Yee grid): z-dipole at the centre of a cube, three mirrors with the dipole's parities (1/8 of the unknowns); 1 minute at the default resolution |
| [`mechanical_2d.jl`](mechanical_2d.jl) | plane-stress mechanical resonator in a stiff substrate with a PML (anchor loss): `optimize_binary` maximizes the power a point force injects at a resonance at the target frequency, with two elastic materials |
| [`te_acoustic_2d.jl`](te_acoustic_2d.jl) | the 2D cavity in TE (H_z, design in the stiffness, magnetic dipole) and in pressure acoustics (dense slow solid, monopole), both with `optimize_binary` |
| [`fabry_perot.jl`](fabry_perot.jl) | not an example: the textbook 1D cavity that `cavity_1d.jl` and the tests compare with |

The cavity examples follow the setups of Optics Express 34(5), 7629. The scripts that reproduce the paper's figures with the
paper's algorithm are on branch `george-paper` and at tag `paper-v1`.
