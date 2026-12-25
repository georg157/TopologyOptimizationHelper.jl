# `examples/`: complete scripts

↑ [Repository root](../README.md)

One script per kind of cavity. Each defines a grid, a design region and a source, runs the optimizer from a
random start and prints the result. `cavity_2d.jl` is the best starting point: it uses the 2D geometry of the Optics Express
paper.

```bash
make example NAME=cavity_2d
make example NAME=cavity_2d RESOLUTION=30 MAXEVAL=1000      # finer grid, larger budget
```

A result line reads `CavityResult(value=…, ω₀=…, Q=…, … evals, …)`: the LDOS enhancement, the complex
resonance frequency (its real part should be the target, 2π), the quality factor, the budget used, and why
the run stopped. `MAXEVAL_REACHED` is normal; a larger budget usually gives a better design.

| file | shows |
|---|---|
| [`cavity_1d.jl`](cavity_1d.jl) | `optimize_gray`: climb until the resonance reaches ω, then follow the ridge Re ω̂₀ = ω; compared with the Fabry–Pérot reference |
| [`cavity_2d.jl`](cavity_2d.jl) | `optimize_binary`: 2D E_z cavity with conic filter and mirror symmetry, ramped from gray (tanh) to exactly binary (β = ∞, sub-pixel-smoothed) |
| [`cavity_3d.jl`](cavity_3d.jl) | `optimize_binary` in 3D: scalar Helmholtz cavity in a cube, three mirror symmetries (1/8 of the grid); 1 minute at the default resolution |
| [`maxwell_3d.jl`](maxwell_3d.jl) | `optimize_binary` with the full vector Maxwell equations (`Maxwell3D`, Yee grid): z-dipole at the center of a cube, three mirrors with the dipole's parities (1/8 of the unknowns); 1 minute at the default resolution |
| [`gearbox_2d.jl`](gearbox_2d.jl) | polar coordinates: a disc with 8-fold teeth on 1/16 of a `PolarGrid`, against the best rings on a `RadialGrid`, as in the [Gearbox cavities](https://arxiv.org/abs/2610.42003) paper; 2 to 3 minutes at the default resolution |
| [`finer_grid.jl`](finer_grid.jl) | a 3D cavity on a `CylindricalGrid` (ε = 12, `Maxwell3D`), moved to twice the resolution and optimized for 30 and 100 more pole solves; 2 to 3 minutes at the default resolution |
| [`mechanical_2d.jl`](mechanical_2d.jl) | plane-stress mechanical resonator in a stiff substrate with a PML (anchor loss): `optimize_binary` maximizes the power a point force injects at a resonance at the target frequency, with two elastic materials |
| [`te_acoustic_2d.jl`](te_acoustic_2d.jl) | the 2D cavity in TE (H_z, design in the stiffness, magnetic dipole) and in pressure acoustics (dense slow solid, monopole), both with `optimize_binary` |
| [`fabry_perot.jl`](fabry_perot.jl) | helper: the quarter-wave Fabry–Pérot cavity that `cavity_1d.jl` and the tests compare with |

## Gearbox cavity

`gearbox_2d.jl` with its defaults (ε = 3, radii 0.2 to 1.9 wavelengths, resolution 80, 500 pole solves per run). The last two columns are
the LDOS enhancement of the same design rebuilt on finer grids, at its own peak:

| disc | LDOS enhancement | Q | at resolution 160 | at 320 |
|---|---|---|---|---|
| best rings (the same from five random starts) | 128 | 308 | 127 | 127 |
| 8-fold teeth | 3122 | 10 600 | 3145 | 3110 |

The paper reports Q = 16 000 for its 8-fold disc of this size. At resolution 60 one design lost 40 % of its LDOS on a
finer grid and another kept 97 %, so rebuild a design on a finer grid before you rely on its LDOS.

With `R_out = 3` the same script finds 8-fold teeth with a much stronger resonance:

| disc of radius 3 | LDOS enhancement | Q | at resolution 160 | at 320 |
|---|---|---|---|---|
| best rings (from three starts) | 3170 | 7700 | 3170 | not run |
| 8-fold teeth | 1 060 000 | 3 000 000 | 983 000 | 857 000 |

At resolution 320 the teeth have Q = 2 400 000; the paper reports 4 500 000. This run takes 4 to 5 minutes and 1.7 GB.

The cavity examples follow the setups of Optics Express 34(5), 7629, except `gearbox_2d.jl`. The scripts that reproduce the paper's
figures with the paper's algorithm are at tag `paper-v1`.
