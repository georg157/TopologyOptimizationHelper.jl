# `src/` — package source

↑ [Repository root](../README.md)

| file | contents |
|---|---|
| [`TopologyOptimizationHelper.jl`](TopologyOptimizationHelper.jl) | module definition, imports, exports |
| [`grid.jl`](grid.jl) | `Grid` (1D/2D Cartesian + PML), coordinates, masks (box, ball, annulus, PML), point sources |
| [`physics.jl`](physics.jl) | `AbstractResonanceProblem` interface; PML-stretched Laplacian; `ScalarHelmholtz` |
| [`design.jl`](design.jl) | `DesignRegion`: symmetry reduction (mirror / C2 / C4), fixed solid/void regions, mask-aware conic filter, tanh / sub-pixel projections, interpolation, adjoints |
| [`solve.jl`](solve.jl) | LDOS (also bandwidth-averaged, at a complex frequency) and its adjoint gradient; shift-invert resonances with fast mode tracking, eigen-sensitivities; modal (quasinormal-mode) LDOS = Purcell Q/V with a deflated adjoint for the eigenvector; `ShiftedSolver` (one LU serves every nearby frequency) |
| [`evaluator.jl`](evaluator.jl) | `CavityProblem`, objectives and constraints, mode selection, `CavityEvaluator` and `evaluate!` (one factorization per evaluation), `PrecisionLimitError` |
| [`algorithms.jl`](algorithms.jl) | dispatch to NLopt (CCSAQ, MMA, SLSQP, L-BFGS, …) and this package's augmented Lagrangian (least-squares initial multiplier, adaptive penalty) |
| [`pipeline.jl`](pipeline.jl) | `optimize_cavity` and its stage pipeline (warm-up, main stage, binary step-up, escapes, stall rule), `CavityResult`, `bandwidth_continuation`, successive refinement, threaded `optimize_multistart` |
| [`physics.jl`](physics.jl) | the physics interface; scalar Helmholtz with PML; `SymmetryReduced`, the exact restriction to symmetric fields (used automatically) |
| [`bounds.jl`](bounds.jl) | `ldos_bound`: upper bound on the (bandwidth-averaged) LDOS by the Lagrange dual of the power-conservation relaxation (Newton on the multipliers), and a starting design from its optimal polarization |
| [`references.jl`](references.jl) | analytic reference designs (quarter-wave Fabry–Pérot) |

## Data flow

```
p ──S──▶ x ──W──▶ ρ̃ ──P──▶ ρ̂ ──interp──▶ ε ──▶ A(ω)=K−ω²M(ε) ──▶ LDOS, ω₀, Q
                design.jl                 physics.jl          solve.jl
◀───────────────────── design_vjp ◀──── complex gradients ◀───────┘
              evaluator.jl evaluates · algorithms.jl steps · pipeline.jl orchestrates
```

## Adding a new physics

Subtype `AbstractResonanceProblem` and implement `stiffness`, `mass`, `stiffness_vjp`,
`mass_vjp` and `parameter_length` (see the docstring in `physics.jl`). Everything in
`solve.jl`, `evaluator.jl` and the optimizers then works unchanged. The method follows Optics Express
34(5), 7629; the physics-agnostic form is what makes it transferable (acoustics, elasticity,
quantum wells; see the roadmap in the root README).

## Exploiting structure: symmetry reduction

When the design region, the background and the source are symmetric (mirror x/y, C2, C4),
`CavityProblem` solves on the symmetric fields only: `PᵀKP − ω² diag(Pᵀε)`, with `P` the
orbit-copy matrix. This is exact for the LDOS of the source and for every mode the source can
excite. It is again complex symmetric with a diagonal mass matrix, so nothing downstream
changes. Measured on the 2D emitter (C2v, 75 × 75 nodes): 5625 → 1444 unknowns, an evaluation
takes 11 ms instead of 40 ms, and a 300-evaluation run 3.1 s instead of 14 s. It also removes
the modes of the other symmetry classes. On the full grid, the eigenvalue nearest ω is
sometimes such a mode: the source cannot excite it, and its LDOS gradient is exactly zero.

The centre must be a grid node for a centred point source to be symmetric, so use an odd
node count along each mirrored axis. `CavityProblem` reports when it falls back to the full
grid.

## Mode selection: the main cause of stalling

Instrumenting 8 stalled runs of the plain method (2D emitter, 1500 evaluations) showed two
self-inflicted failure modes of the former default, overlap tracking with a reference that is
refreshed between augmented-Lagrangian subproblems:
- the tracked frequency jumped by more than 2 % 40–118 times per run, often with Q dropping 3×
  (bouncing);
- the frequency constraint could not settle, so the penalty grew 10× per outer step to its
  cap of 10⁸ within about 350 evaluations. Design steps then shrank about 100× (stalling).

Selecting the mode nearest ω instead, with nothing else changed, gave geometric-mean LDOS
4.5·10⁴ instead of 230. Every run reached Q ≥ 5·10⁴, and 6 of 8 converged on their own. A gentler
penalty growth (2× instead of 10×) only reached about 900. Handing the constraint to CCSA
directly as a two-sided inequality, with no penalty at all, reached about 1. `:nearest` is
now the default, except under inequality constraints. With the bandwidth continuation, the
rule makes no difference (1.7·10⁶ vs 1.8·10⁶). With the source outside the design region,
random starts converge to genuine local optima at LDOS 30–50 under either rule.

## Objectives at high Q, and escaping local optima

**Bandwidth-averaged LDOS** (`objective = :averaged_ldos`, [`averaged_ldos`](solve.jl)). This is
the LDOS averaged over a Lorentzian window of full width ω/Q_bw around the target ω. By
causality it equals the LDOS at the complex frequency ω + iΓ, with Γ = ω/2Q_bw (Liang & Johnson,
Opt. Express 21, 30812 (2013)), so it costs one ordinary solve. It is tested against direct
quadrature of the real-axis LDOS: they agree to O(1/Q_bw), because the PML is stretched at a
fixed frequency. A mode of quality factor Q counts with Q_eff = (1/Q + 1/Q_bw)⁻¹, so:
- the response is well conditioned and saturates at Q ≈ Q_bw, so the precision floor below
  never arises;
- no eigensolve or frequency constraint is needed, because maximizing it at ω pulls a mode onto ω.

**Bandwidth continuation** ([`bandwidth_continuation`](pipeline.jl)) maximizes the averaged
LDOS over one broad window (Q_bw = 30), then switches to `:resonant_ldos` under Re ω₀ = ω. A broad
window blurs the narrow resonance peaks that make the landscape rugged, so the optimizer first
finds a resonator topology; the true objective then lets Q grow. There is no schedule. Each stage
ends when it converges, the broad stage may use at most half the budget, and the augmented
Lagrangian starts from the least-squares multiplier λ₀ = ∇f·∇c/|∇c|², so a warm start needs no
stiff initial penalty. Measured with the same seeds and a total budget of 1500 evaluations,
8 starts each; the cells give the geometric mean of the final LDOS, with the worst and best
starts in brackets:

| problem | resonant LDOS + AL (the paper's method) | broad stage Q_bw = 3 / 10 / **30**, then polish | old schedule Q_bw = 10 → 10⁴ |
|---|---|---|---|
| 2D, 3λ × 3λ, ε ≤ 6, C2v, **source at the centre**, seeds 101–108 | 9.9e2 (1.3e2 … 4.1e4) | 1.9e3 / 1.0e6 / **1.8e6** (1.0e6 … 3.2e6) | 1.6e6 (1.2e6 … 2.6e6) |
| 2D, the paper's setup: **source 0.2λ outside** the design, ε = 6 + 10⁻⁴i, mirror | **36** (25 … 50) | 4.3 / 4.7 / 12 | 11 (10 … 14) |
| 1D, 5λ, ε ≤ 12, source at the centre | 1.3e9 (3.2e8 … 2.14e9) | — | **2.0e9** (1.7e9 … 2.11e9) |

With the emitter inside the design region (the usual Purcell / cavity-QED setting), the broad
stage is decisive: most plain runs stall at Q ≈ 20–150, while every continuation run finds a
Q ≈ 10⁵–10⁶ cavity already in the broad stage. Narrowing the window gradually adds nothing over
a single broad stage. A window that is too broad (Q_bw = 3) does not form a resonator.

**Projection (β) and filter continuation do not help here.** Each design stage running to
convergence (at most half the remaining budget), with β = 2 → 4 → 8, or filter radius
0.3 → 0.2 → 0.1, or both, ending at the target β = 8 and radius 0.1:

| problem | plain | β | filter | both | broad stage + β |
|---|---|---|---|---|---|
| source at the centre | 9.9e2 | 23 | 44 | 63 | 1.5e2 |
| source outside | 36 | 13 | 13 | 5.9 | 4.3 |

A soft projection lets the optimizer settle into gray structures whose resonances disappear
when β is raised, and the frequency constraint has to be recovered at every stage.

**Upper bounds** ([`ldos_bound`](bounds.jl)). These bound the LDOS that *any* structure in the
design region can reach, by the Lagrange dual of the problem relaxed to power-conservation
constraints over clusters of design nodes (Kuang & Miller, PRL 125, 263607 (2020); Chao et al.,
Rep. Prog. Phys. 85, 126401 (2022)). Any feasible dual point is a valid bound, and the dual is
minimized by Newton's method from a closed-form feasible start. A 3λ × 3λ region (2025 nodes)
takes about 10 s. The averaged LDOS is bounded for every Q_bw; the single-frequency LDOS is
bounded only with material loss. Measured on the problems above, with Q_bw = 10 / 10² / 10³ / 10⁴:

| problem | bound (1 cluster) | achieved |
|---|---|---|
| source at the centre | 15 / 153 / 1.5e3 / 1.5e4 (= 1.53 Q_bw) | LDOS ≈ 1.0 Q (designs at 65–90 % of the per-Q limit) |
| source outside | 1.8 / 4.2 / 17 / 88 (lossy: ≤ 955 at a single frequency) | 50 at Q ≈ 1.5e4 |

16 clusters tighten these by about 1 %. The table explains the outside case. A broad window
can gain at most about 2 there, so the broad stage optimizes a near-field reflector rather than
a resonator, and continuation cannot help. The room left is at high Q, up to the
single-frequency bound.

**Starting from the bound** (`ldos_bound(problem).info.design`). The dual's optimal
polarization p* defines a relaxed permittivity on each node, ρ = Re(p*/u)/Δ. Clamped to [0, 1],
it is a deterministic starting design that knows where the field of an optimal structure
lives. For the outside source (lossy, single-frequency bound) a single run from it reached
**LDOS 103** at Q = 1.0e4, against 36 (best 50) for 8 random starts and 85 for the best
β-continuation run. Seeding from a broad-window bound (Q_bw = 30) instead gave 21, because that
bound is also a reflector. With the source at the centre, the Q_bw = 30 seed followed by the
continuation gave 1.5e6, on par with random starts.

Rule of thumb, with no tuning: with material loss, start from the single-frequency bound's
design; with a lossless emitter inside the design region, use `bandwidth_continuation`. Use
`ldos_bound` to see how much room is left.

**Modal (quasinormal-mode) LDOS** (`objective = :modal_ldos`): Purcell Q/V from the eigenpair
alone. It agrees with the driven LDOS to 1e-9 at Q ≈ 4·10⁷. It is useful for analysis, but it
did not help escape plateaus when used as an alternative objective.

**Precision floor of lossless designs.** Unregularized, the optimizer drives Q to about
10¹⁴–10¹⁵, where Im ω₀ ≈ Re ω₀/2Q is below the round-off of the eigenvalue. Q, the LDOS at
Re ω₀ and the modal LDOS are then all noise, and the LDOS turns negative (paper-v1 crashed in
`log` here). `evaluate!` raises `PrecisionLimitError`, and `optimize_cavity` returns the best
iterate with return code `:PRECISION_LIMIT`. The remedies are the averaged LDOS (Q capped at
Q_bw) or material loss (complex `ε_max`).

