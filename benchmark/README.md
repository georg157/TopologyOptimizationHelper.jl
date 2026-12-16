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
