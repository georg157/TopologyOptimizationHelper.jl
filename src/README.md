# `src/` — package source

↑ [Repository root](../README.md)

| file | contents |
|---|---|
| [`TopologyOptimizationHelper.jl`](TopologyOptimizationHelper.jl) | module definition, imports, exports |
| [`grid.jl`](grid.jl) | `Grid` (1D/2D Cartesian + PML), coordinates, masks (box, ball, annulus, PML), point sources |
| [`physics.jl`](physics.jl) | `AbstractResonanceProblem` interface; PML-stretched Laplacian; `ScalarHelmholtz` |
| [`design.jl`](design.jl) | `DesignRegion`: symmetry reduction (mirror / C2 / C4), fixed solid/void regions, mask-aware conic filter, tanh / sub-pixel projections, interpolation, adjoints |
| [`solve.jl`](solve.jl) | LDOS (also bandwidth-averaged, at a complex frequency) and its adjoint gradient; shift-invert resonances with fast mode tracking, eigen-sensitivities; modal (quasinormal-mode) LDOS = Purcell Q/V with a deflated adjoint for the eigenvector; `ShiftedSolver` (one LU serves every nearby frequency) |
| [`optimize.jl`](optimize.jl) | `CavityProblem`, `CavityEvaluator`, `optimize_cavity` (augmented Lagrangian + NLopt, graceful stop at the precision limit), `bandwidth_continuation`, successive refinement, threaded `optimize_multistart` |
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

**Bandwidth continuation** ([`bandwidth_continuation`](optimize.jl)) maximizes the averaged
LDOS for Q_bw = 10, 100, 10³, 10⁴ in turn, then polishes with `:resonant_ldos` under Re ω₀ = ω
(stiff initial penalty). A broad window blurs the narrow resonance peaks that make the landscape
rugged. The optimizer first finds the structure with the best broadband response, and narrowing
the window then lets Q grow. Measured with the same seeds and the same total budget of 1500
evaluations, 8 starts each; the cells give the geometric mean of the final LDOS, with the worst
and best starts in brackets:

| problem | resonant LDOS + AL (the paper's method) | continuation from Q_bw = 10 | continuation from Q_bw = 100 |
|---|---|---|---|
| 2D, 3λ × 3λ, ε ≤ 6, C2v, **source at the centre**, seeds 1–8 | 1.8e3 (1.9e2 … 1.2e5) | **1.5e6** (6.3e5 … 3.8e6) | — |
| same problem, seeds 101–108 | 9.9e2 (1.3e2 … 4.1e4) | **1.6e6** (1.2e6 … 2.6e6) | 7.8e4 (3.1e4 … 2.5e5) |
| 2D, the paper's setup: **source 0.2λ outside** the design, ε = 6 + 10⁻⁴i, mirror | **36** (25 … 50) | 11 (10 … 14) | 32 (23 … 62) |
| 1D, 5λ, ε ≤ 12, source at the centre | 1.3e9 (3.2e8 … 2.14e9) | **2.0e9** (1.7e9 … 2.11e9) | — |

When the emitter sits inside the design region (the usual Purcell / cavity-QED setting),
continuation is decisive. Six of eight plain runs stall at Q ≈ 20–150, while every continuation
run finds a Q ≈ 10⁶ cavity, about 1000× better, in half the wall time (the stages skip
eigensolves). Running only the final window (Q_bw = 10⁴ alone, then the polish) reached 3.4e4,
so the gain comes from the schedule.

It is **not** universal. With the source outside the design region, the broadest window rewards
a low-Q, antenna-like structure next to the source, and narrowing the window does not leave that
basin. Starting at Q_bw ≈ 100 restores parity with the plain method and gives the best single
design. Rule of thumb: start at Q_bw ≈ 10 for an embedded emitter and ≈ 100 otherwise. With
threads to spare, run both schedules and the plain method as a multistart (`optimize_multistart`)
and keep the best.

**Modal (quasinormal-mode) LDOS** (`objective = :modal_ldos`): Purcell Q/V from the eigenpair
alone. It agrees with the driven LDOS to 1e-9 at Q ≈ 4·10⁷. It is useful for analysis, but it
did not help escape plateaus when used as an alternative objective.

**Precision floor of lossless designs.** Unregularized, the optimizer drives Q to about
10¹⁴–10¹⁵, where Im ω₀ ≈ Re ω₀/2Q is below the round-off of the eigenvalue. Q, the LDOS at
Re ω₀ and the modal LDOS are then all noise, and the LDOS turns negative (paper-v1 crashed in
`log` here). `evaluate!` raises `PrecisionLimitError`, and `optimize_cavity` returns the best
iterate with return code `:PRECISION_LIMIT`. The remedies are the averaged LDOS (Q capped at
Q_bw) or material loss (complex `ε_max`).

