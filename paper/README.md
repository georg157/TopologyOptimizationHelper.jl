# `paper/` — reproducing the publications

↑ [Repository root](../README.md)

* **Eigenvalue-accelerated LDOS optimization of high-Q optical resonances**, Optics Express 34(5), 7629 (2026): [article](https://opg.optica.org/oe/fulltext.cfm?uri=oe-34-5-7629).
  Original code: tag [`paper-v1`](https://github.com/georg157/TopologyOptimizationHelper.jl/tree/paper-v1).
* **Gearbox cavities: Ultrahigh wave confinement via broken rotational symmetry**: [arXiv:2610.42003](https://arxiv.org/abs/2610.42003).

```bash
julia --project=paper -e 'using Pkg; Pkg.develop(path="."); Pkg.instantiate()'
julia --project=paper paper/<script>.jl          # data goes to paper/results/ (git-ignored)
```

| script | paper figure | content |
|---|---|---|
| [`ldos_1d.jl`](ldos_1d.jl) | Fig. TODO | 1D: LDOS at ω, LDOS at Re ω₀ (inequality, as published, and equality), Fabry–Pérot reference |
| [`successive_refinement_1d.jl`](successive_refinement_1d.jl) | Fig. TODO | 1D successive refinement of the design-region width |
| [`cavity_2d.jl`](cavity_2d.jl) | Fig. TODO | 2D cavity, paper geometry (resolution and budget via `ENV`) |
| [`compare_legacy.jl`](compare_legacy.jl) | — | paper-v1 code vs. this version on the same configurations |

> Figure numbers are marked TODO until they are checked against the published article.

## paper-v1 vs. now (`compare_legacy.jl`, default budgets, one CPU core)

| case | implementation | LDOS/LDOS₀ | Re ω₀ | Q | s / eval |
|---|---|---:|---:|---:|---:|
| 1D LDOS(ω), CCSA, 200 evals | paper-v1 | 896.5 | 6.2814 | 2.70e3 | 0.042 |
| | new | 2410 | 6.2832 | 7.12e3 | 0.019 |
| 1D mod-LDOS, Re ω₀ ≥ ω, 1000 evals | paper-v1 | 8.677e4 | 6.283185 | 1.445e5 | 0.0052 |
| | new, same formulation | **8.677e4** | 6.283185 | **1.445e5** | 0.0015 |
| | new, Re ω₀ = ω (AL + CCSAQ, log) | **2.263e5** | 6.283189 | **3.223e5** | 0.0014 |
| 2D LDOS(ω), 100 evals, res 20 | paper-v1 | 3.63 | 6.279 | 80 | 0.210 |
| | new | 3.60 | 6.253 | 35 | 0.045 |
| 2D mod-LDOS, 100 evals, res 20 | paper-v1 (Re ω₀ ≥ ω) | 5.28 | 6.281 | 134 | 0.240 |
| | new (Re ω₀ = ω, unconverged at 100) | 13.6 | 5.698 | 426 | 0.150 |

s/eval here are whole-run averages *including Julia's first-call compilation*; the clean
per-evaluation comparison is in [`benchmark/`](../benchmark/README.md) (5–6× at every size).

What this shows:
* With the published formulation, the new code reproduces paper-v1's 1D result to all
  printed digits (the 1D code had no gradient bugs), at 3.4× lower cost per evaluation.
* The equality-constrained augmented Lagrangian finds a 2.6× larger LDOS and 2.2× higher Q
  for the same budget.
* 2D numbers differ partly because of the fixed bugs: the paper-v1 2D PML was 4× too weak at
  dpml = 0.5, and its ρ-gradients lacked the ∂ε/∂ρ = 5 factor. With larger budgets (≈ 500
  evaluations) the new 2D run lands on Re ω₀ = ω to 10⁻⁷.
