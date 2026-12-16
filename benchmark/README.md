# `benchmark/` — performance measurements and the legacy implementation

↑ [Repository root](../README.md)

| file | contents |
|---|---|
| [`legacy.jl`](legacy.jl) | verbatim copy of `src/` at tag `paper-v1` (module `Legacy`, PyPlot removed), so old and new can run side by side |
| [`pipeline.jl`](pipeline.jl) | end-to-end optimizer benchmark: 3 source placements × 4 seeds, equal budget; one summary line per run and the full history as CSV in `benchmark/results/` |
| [`per_evaluation.jl`](per_evaluation.jl) | seconds per objective + constraint evaluation, paper-v1 vs. now, on the paper's 2D problem |

```bash
RESOLUTIONS=20,40,80 julia --project=paper benchmark/per_evaluation.jl
```

## Results (Phase 1)

2D paper geometry (4λ × 4λ, 3λ × 3λ design), mod-LDOS objective + frequency constraint,
one evaluation = what the optimizer calls per iteration. Medians of 5; 1 Julia thread,
2 BLAS threads, 4-core cloud VM, Julia 1.10.

| resolution | unknowns | design vars | paper-v1 | now | speedup |
|---:|---:|---:|---:|---:|---:|
| 20 | 10 000 | 3 600 | 0.257 s | 0.043 s | **6.0×** |
| 40 | 40 000 | 14 400 | 1.222 s | 0.230 s | **5.3×** |
| 80 | 160 000 | 57 600 | 6.858 s | 1.259 s | **5.4×** |

Where it comes from:

| paper-v1, per evaluation | now |
|---|---|
| objective: LU of E⁻¹A + 30-vector Arnoldi + LU of A(Re ω₀) | **one** LU of A(σ), symbolic analysis reused (`lu!`, −20%) |
| constraint: another LU + another Arnoldi (same point!) | shared cached evaluation |
| Arnoldi tol ≈ 1e-14, Krylov dim 30 (≈ 60 solves) | tol 1e-8 + Rayleigh-quotient polish: ω₀ still exact to 1e-16, gradient to 1e-9 (≈ 12 solves) |
| mode tracking: — | 1-mode fast path accepted when overlap ≥ 0.9, 4-mode rule otherwise |
| LDOS at Re ω₀: fresh LU | GMRES preconditioned by the LU at σ + iterative refinement to LU-level backward error (1e-13); LU fallback, never needed in tests |

Parallelism: `optimize_multistart` runs independent starts on Julia threads (identical
results to sequential runs, tested with 4 threads). A multithreaded factorization (MKL
Pardiso, complex-symmetric LDLᵀ) was measured: 6–7× faster *factorizations* on 4 threads,
but its triangular solves are ~1.7× slower than UMFPACK's, and an evaluation needs ~15
sequential solves, so overall it broke even at these sizes. It becomes worthwhile for
larger 2D/3D problems where factorization dominates, and is planned as an optional
package extension.

## Results: end-to-end pipeline (`pipeline.jl`)

2D paper geometry (4λ × 4λ, 3λ × 3λ design, ε = 6 + 10⁻⁴i, filter radius 0.1λ, tanh β = 8),
resolution 30, 4500 evaluations per run, random starts `0.4 + 0.2·rand(MersenneTwister(100 + seed))`.
Score: LDOS at Re ω₀ (vacuum-normalized) of the returned design, which has the target within
its linewidth, |Re ω₀ − ω| ≤ −Im ω₀. Runs are deterministic (a rerun reproduced every value).

| source | method | seed 1 | seed 2 | seed 3 | seed 4 | geometric mean |
|---|---|---:|---:|---:|---:|---:|
| centre | paper | 3.9e4 | 3.2e4 | 3.4e4 | 2.8e4 | 3.3e4 |
| centre | default, gray | 9.4e4 | 6.0e4 | 9.3e4 | 8.4e4 | 8.1e4 |
| centre | default, binary | 9.6e4 | 9.8e4 | 6.5e4 | 1.0e5 | **8.9e4** |
| off-centre | paper | 2.7e4 | 2.6e4 | 2.1e4 | 2.1e4 | 2.4e4 |
| off-centre | default, gray | 6.8e4 | 6.5e4 | 5.2e4 | 6.9e4 | 6.3e4 |
| off-centre | default, binary | 4.9e4 | 7.2e4 | 6.6e4 | 7.3e4 | **6.4e4** |
| outside | paper | 180 | 200 | 170 | 210 | 190 |
| outside | default, gray | 229 | 294 | 233 | 266 | 253 |
| outside | default, binary | 214 | 133 | 76 | 218 | **147** |

"paper": ≤ 1000 fixed-frequency log-LDOS steps, then CCSAQ on log LDOS with Re ω₀ ≥ ω and
nearest-mode selection (Opt. Express 34(5), 7629); these rows were run with the same method
from an earlier harness, before `pipeline.jl` existed. "default, gray": `optimize_cavity`
defaults before the binary step-up (commit 432d997); "default, binary": with the step-up at
the first stall (commit b2639b1), which returns an exactly binary design. Wall time ≈ 15–30 min
per run on one core.

Gray scores are not reachable by binary designs. The four gray outside designs, thresholded,
score 1–13; after a further 500-evaluation binary polish, 1.2–309 (geometric mean ≈ 24),
against 147 for the step-up. The paper rows are gray (tanh β = 8) too. Stepping up later, at
the first escape that finds nothing better, did not help on the 12 runs (centre 9.2e4 with
one run never stepping up and ending gray, off-centre 6.1e4, outside 136).

Budget: at 3000 of 4500 evaluations the default has 80–98% of its final value; no run had
plateaued, so a smaller budget costs quality.

