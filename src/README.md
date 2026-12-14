# `src/` — package source

↑ [Repository root](../README.md)

| file | contents |
|---|---|
| [`TopologyOptimizationHelper.jl`](TopologyOptimizationHelper.jl) | module definition, imports, exports |
| [`grid.jl`](grid.jl) | `Grid` (1D/2D Cartesian + PML), coordinates, masks (box, ball, annulus, PML), point sources |
| [`physics.jl`](physics.jl) | `AbstractResonanceProblem` interface; PML-stretched Laplacian; `ScalarHelmholtz` |
| [`design.jl`](design.jl) | `DesignRegion`: symmetry reduction (mirror / C2 / C4), fixed solid/void regions, mask-aware conic filter, tanh / sub-pixel projections, interpolation, adjoints |
| [`solve.jl`](solve.jl) | LDOS and its adjoint gradient; shift-invert resonances with fast mode tracking, eigen-sensitivities; modal (quasinormal-mode) LDOS = Purcell Q/V with a deflated adjoint for the eigenvector; `ShiftedSolver` (one LU serves every nearby frequency) |
| [`optimize.jl`](optimize.jl) | `CavityProblem`, `CavityEvaluator`, `optimize_cavity` (augmented Lagrangian + NLopt, optional stall escape to modal Q/V, graceful stop at the precision limit), successive refinement, threaded `optimize_multistart` |
| [`references.jl`](references.jl) | analytic reference designs (quarter-wave Fabry–Pérot) |

## Data flow

```
p ──S──▶ x ──W──▶ ρ̃ ──P──▶ ρ̂ ──interp──▶ ε ──▶ A(ω)=K−ω²M(ε) ──▶ LDOS, ω₀, Q
                design.jl                 physics.jl          solve.jl
◀───────────────────── design_vjp ◀──── complex gradients ◀───────┘
                                   optimize.jl orchestrates
```

## Adding a new physics

Subtype `AbstractResonanceProblem` and implement `stiffness`, `mass`, `stiffness_vjp`,
`mass_vjp` and `parameter_length` (see the docstring in `physics.jl`). Everything in
`solve.jl` and `optimize.jl` then works unchanged. The method follows Optics Express
34(5), 7629; the physics-agnostic form is what makes it transferable (acoustics, elasticity,
quantum wells; see the roadmap in the root README).

## High Q: what limits the optimizer, and the modal escape

`objective = :modal_ldos` evaluates the single-mode LDOS
`Im[(b†u)(bᵀu) / ((ω₀² − (Re ω₀)²) uᵀMu)] ≈ Re[(b†u)(bᵀu)/uᵀMu] · Q/(Re ω₀)²` (Purcell Q/V)
from the eigenpair alone, so no driven solve at the nearly singular `A(Re ω₀)` is needed. It agrees
with the driven LDOS to 1e-9 relative at Q ≈ 4·10⁷ (tested). Its gradient needs the eigenvector
derivative, which costs one deflated adjoint solve on the factorization the evaluation already has.

`optimize_cavity(...; escape = :modal)` watches the augmented-Lagrangian outer iterations. When
the true objective stalls (gains less than `stall_tol` over `escape_patience` outer steps while
the constraint is not still improving) or bounces (Δf alternates sign four times in a row), it runs
`escape_subproblems` subproblems on the modal objective and then switches back. Safeguards:
objectives change only between subproblems, so every subproblem is a fixed smooth problem; at most
`max_escapes` escapes, and only with enough budget left to finish on the true objective; the
best feasible true-objective iterate is returned.

**Measured effect: none so far.** Same seeds, AL + CCSAQ, `escape=:none` vs `:modal`; the 1D
problems are mirror-symmetric with ε_max = 12, and the 2D problem is C2v-symmetric with
ε_max = 6, a filter and tanh β = 8:

| problem | budget | Q reached | geometric mean of final LDOS (none → modal) |
|---|---|---|---|
| 1D, 5λ, lossless | 1500 | ≈ 6·10⁹ | 1.255e9 → 1.253e9 (escapes fired, no gain) |
| 1D, 10λ, Im ε = 1e-9 | 3000 | ≈ 2–5·10¹⁰ | 8.08e9 → 8.07e9 (escapes fired, no gain) |
| 1D, 10λ, lossless | 3000 | 10¹⁴–10¹⁵ | both stop at `:PRECISION_LIMIT` (see below) |
| 2D, 3λ × 3λ, lossless | 1500 | up to 5·10⁵ | detector never fired |

Where the driven LDOS is still well conditioned (Q ≲ 10¹⁰ here), the plateaus were genuine
local optima, and changing the objective's conditioning does not move them. Escape is
therefore off by default and kept as an experiment.

**The real high-Q failure is precision, not conditioning.** For a lossless cavity, the
optimizer drives Q to about 10¹⁴–10¹⁵ within a few hundred evaluations. There
`Im λ = 2 Re ω₀ Im ω₀ ≈ (Re ω₀)²/Q` drops below the round-off of λ itself (about
ε_mach·‖K‖), so Q, the driven LDOS and the modal LDOS are all noise. The driven LDOS even
turns negative, and Q can come out negative. paper-v1 would crash on `log` there. Now
`evaluate!` throws a `PrecisionLimitError`, and `optimize_cavity` returns the best iterate
with return code `:PRECISION_LIMIT` and a warning. The remedy is physical regularization:
material loss (complex `ε_max`, Q ≲ Re ε/Im ε), or a bandwidth-averaged LDOS (complex
frequency; not implemented yet).
