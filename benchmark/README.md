# `benchmark/`: performance measurements and the legacy implementation

↑ [Repository root](../README.md)

| file | contents |
|---|---|
| [`legacy.jl`](legacy.jl) | verbatim copy of `src/` as published, commit `8a0b588` (module `Legacy`, PyPlot removed), so old and new can run side by side |
| [`pipeline.jl`](pipeline.jl) | end-to-end benchmark of `optimize_gray` / `optimize_binary`: 3 source placements × seeds, equal factorization budget; one summary line per run and the history as CSV in `benchmark/results/` |
| [`suite.jl`](suite.jl) | every method on every problem, scored as a fraction of the problem's LDOS bound |
| [`per_evaluation.jl`](per_evaluation.jl) | seconds per evaluation, the published code (objective + constraint) vs. one `PoleObjective` call, on the paper's 2D problem |
| [`meep_ring.py`](meep_ring.py), [`meep_sphere.py`](meep_sphere.py), [`meep_disc.py`](meep_disc.py) | the independent checks below, in Meep |

```bash
make bench NAME=per_evaluation RESOLUTIONS=20,40,80
make bench NAME=pipeline ARGS="binary off 1 30 1000"
```

The paper's method is at tag `paper-v1` (commit `8a0b588` for the code as published). The earlier
`optimize_cavity` pipeline and its measurements are at commit `946f48a`.

## Independent check: Meep

The ring resonator of Meep's tutorial (n = 3.4, inner radius 1, width 1, E_z), three modes. Meep
1.36 runs in the time domain (Harminv); this package solves for the resonance directly. At equal
resolution the frequencies agree to 0.01% and Q to 0.15%. On every run, `test/test_meep.jl`
checks this package at resolution 20 against Meep at 40, to 0.1% in frequency and 1% in Q.

| resolution | Meep f, Q | this package f, Q |
|---|---|---|
| 20 | 0.118160, 77.4 | 0.118152, 77.3 |
| 20 | 0.147362, 345.1 | 0.147348, 345.4 |
| 20 | 0.175645, 1646.4 | 0.175630, 1647.0 |
| 40 | 0.118184, 77.3 | 0.118179, 77.2 |
| 40 | 0.147413, 344.2 | 0.147404, 344.3 |
| 40 | 0.175746, 1637.3 | 0.175739, 1637.5 |

### Sphere

The mode l = 3, m = 0 of a sphere in 3D, whose field crosses the surface (ε = 12, Q = 149, exact frequency known). Error at
resolution 16, rms over four radii, Meep from [`meep_sphere.py`](meep_sphere.py):

| permittivity in pixels cut by the surface | wave speed | frequency | linewidth |
|---|---|---:|---:|
| mean for every direction (this package up to 0.2.0) | plain | 5.0% | 51% |
| none, Meep | plain | 4.2% | 24% |
| none, this package | plain | 3.5% | 25% |
| tensor, Meep | plain | 2.7% | 57% |
| tensor, this package (`correct_wave_speed = false`) | plain | 2.6% | 52% |
| tensor, this package | corrected | 1.4% | 22% |

### Disc on a cylindrical grid

The LDOS of a dipole at the center of a disc with smooth edges and ε up to 12 ([`meep_disc.py`](meep_disc.py)), at 13 frequencies from
0.85 to 1.15. This package at resolution 160 against Meep at 40 and 80, extrapolated to step 0:

| dipole | mean difference | largest |
|---|---:|---:|
| along the axis | 0.5% | 2.0% |
| across the axis | 0.9% | 2.9% |

## Results: binary designs (`pipeline.jl`)

2D paper geometry (4λ × 4λ, 3λ × 3λ design, ε = 6 + 10⁻⁴i, filter radius 0.1λ, tanh β = 8),
resolution 30, 1000 factorizations per run, random starts `0.4 + 0.2·rand(MersenneTwister(100 + seed))`.
Score: LDOS at Re ω₀ (vacuum-normalized) of the returned design evaluated with the exactly
binary map; every run below ends with ω within the half-width. MKL Pardiso, 4 threads, one run
at a time. "previous default": `optimize_cavity` (warm-up, CCSAQ main stage, binary step-up,
escapes), as of commit 946f48a.

| source | seed | `optimize_binary` | earlier `optimize_binary` | one gray→binary pass | previous default |
|---|---:|---:|---:|---:|---:|
| center | 1 | 6.5e4 (29 s) | 6.6e4 (47 s) | 5.9e4 (42 s) | 6.8e4 (109 s) |
| center | 2 | 6.3e4 (29 s) | 5.7e4 (53 s) | 5.4e4 (44 s) | 5.6e4 (85 s) |
| off-center | 1 | 4.3e4 (61 s) | 3.3e4 (51 s) | 3.8e4 (44 s) | 2.2e4 (164 s) |
| off-center | 2 | 4.1e4 (57 s) | 4.4e4 (50 s) | 4.3e4 (45 s) | 2.5e4 (261 s) |
| outside | 1 | 168 (42 s) | 163 (64 s) | 2.4, off target (38 s) | 62 (140 s) |
| outside | 2 | 268 (44 s) | 239 (55 s) | 174 (49 s) | 25 (127 s) |

Against the previous default, the current code gives 0.96–1.1× the LDOS at the center, 1.6–2.0× off-center and
2.7–11× outside, in 22–37 % of the time. For the earlier code these ratios were 1.5–1.8× off-center and 2.6–10×
outside.

Cycling between gray and binary stages beat a single gray→binary pass on 5 of 6 runs.

The first column is the current code (commit 950c670: retraction to 0.1 half-width, reused
stage-start factorizations, Pardiso for the reported resonance); "earlier" retracted to 10⁻⁶.
The other columns used the earlier code.

## Results: 3D

The 2D problem's 3D analogue (`examples/cavity_3d.jl`): 1.6λ cube with 0.5λ PML, 1.4λ
design region, scalar Helmholtz, source at the center, three mirror symmetries (1/8 of the
grid), `optimize_binary`, 1000 factorizations, MKL Pardiso. Version 0.2.0, Julia 1.13.4,
4 cores of an Intel Xeon at 2.1 GHz, one run at a time, times including compilation:

| resolution | unknowns (full grid) | start (seed) | LDOS | Q | time |
|---:|---:|---:|---:|---:|---:|
| 20 | 17 576 (140 608) | 1 | 2.7e3 | 2.2e3 | 107 s |
| 30 | 59 319 (474 552) | 1 | 9.5e3 | 6.6e3 | 542 s |
| 40 | 140 608 (1 124 864) | 1 | 9.1e3 | 6.4e3 | 40 min (5 GB) |

The result depends on the random start, and seed 1 at resolution 20 is an unlucky one. Seeds 1–9 there give a median LDOS
of 9.2e3: eight reach 7.9e3–9.9e3, and seed 1 stops at 2.7e3 (one solver thread each, four runs at a time). Run several
starts and keep the best. A seed also means a different start at each resolution, and on Julia 1.10 than on 1.11 and later.

Measured with earlier code: at resolution 40 one factorization takes 3.3 s, a backsolve 0.09 s. Replacing the
factorization by GMRES preconditioned with a stale one (from 1 to 10 designs back) needs a
median 7–17 backsolves per solve and about four solves per evaluation, so it costs more than
refactorizing at every resolution measured (20, 30, 40).
