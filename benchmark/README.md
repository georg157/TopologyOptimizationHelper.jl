# `benchmark/` — performance measurements and the legacy implementation

↑ [Repository root](../README.md)

| file | contents |
|---|---|
| [`legacy.jl`](legacy.jl) | verbatim copy of `src/` at tag `paper-v1` (module `Legacy`, PyPlot removed), so old and new can run side by side |
| [`pipeline.jl`](pipeline.jl) | end-to-end benchmark of `optimize_grey` / `optimize_binary`: 3 source placements × seeds, equal factorization budget; one summary line per run and the history as CSV in `benchmark/results/` |
| [`suite.jl`](suite.jl) | every method on every problem, scored as a fraction of the problem's LDOS bound |
| [`per_evaluation.jl`](per_evaluation.jl) | seconds per evaluation, paper-v1 (objective + constraint) vs. one `PoleObjective` call, on the paper's 2D problem |

```bash
julia --project=benchmark -e 'using Pkg; Pkg.develop(path="."); Pkg.instantiate()'
RESOLUTIONS=20,40,80 julia --project=benchmark benchmark/per_evaluation.jl
julia --project=benchmark benchmark/pipeline.jl binary off 1 30 1000
```

The paper's method, and the earlier `optimize_cavity` pipeline with its measurements, are on
branch `george-paper` (tag `paper-v1` for the paper as published).

## Results: binary designs (`pipeline.jl`)

2D paper geometry (4λ × 4λ, 3λ × 3λ design, ε = 6 + 10⁻⁴i, filter radius 0.1λ, tanh β = 8),
resolution 30, 1000 factorizations per run, random starts `0.4 + 0.2·rand(MersenneTwister(100 + seed))`.
Score: LDOS at Re ω₀ (vacuum-normalized) of the returned design evaluated with the exactly
binary map; every run below ends with ω within the linewidth. MKL Pardiso, 4 threads, one run
at a time. "previous default": `optimize_cavity` (warm-up, CCSAQ main stage, binary step-up,
escapes), as of commit 266b8a7.

| source | seed | `optimize_binary` | one gray→binary pass | previous default |
|---|---:|---:|---:|---:|
| centre | 1 | 6.6e4 (47 s) | 5.9e4 (42 s) | 6.8e4 (109 s) |
| centre | 2 | 5.7e4 (53 s) | 5.4e4 (44 s) | 5.6e4 (85 s) |
| off-centre | 1 | 3.3e4 (51 s) | 3.8e4 (44 s) | 2.2e4 (164 s) |
| off-centre | 2 | 4.4e4 (50 s) | 4.3e4 (45 s) | 2.5e4 (261 s) |
| outside | 1 | 163 (64 s) | 2.4, off target (38 s) | 62 (140 s) |
| outside | 2 | 239 (55 s) | 174 (49 s) | 25 (127 s) |

Cycling between gray and binary stages beat a single gray→binary pass on 5 of 6 runs.
