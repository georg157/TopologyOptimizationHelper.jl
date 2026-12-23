# CLAUDE.md — src/optimize/

↑ [src/CLAUDE.md](../CLAUDE.md) · human docs: [README.md](README.md)

- `optimize_binary` compares passes by the objective. The exact resonance on the whole grid costs
  two full factorizations, so `_report` runs once, at the end.
- `PoleObjective` is a pure function of `p` (invariant 4): its only state is the reused
  factorization, the retraction cache and the history, none of which changes the result.
- A non-finite or non-positive LDOS raises `PrecisionLimitError`. Don't clamp or hide it.
- No schedules: stages end on conditions (ω inside the pole's linewidth, the leave rule
  `_leave_rule` on the ridge, L-BFGS convergence, the budget), never on counts. Don't add
  knobs for stage counts, β steps or windows. `optimize_binary` needs a filtered design:
  unfiltered pixels have no gradient under the β = ∞ map (it throws).
- Ridge following: `retract` takes active-set Newton steps (pixels the step would push past a
  bound are held and the step recomputed: keeps quadratic convergence) and stops within 0.1
  linewidth (measured: tighter wastes factorizations) or when a step fails to halve |δ|.
  `optimize_gray` maps `PrecisionLimitError` to −∞ so the line search backs off. `_tangent!` projects with bounds by bisection on μ; a fixed
  point iteration cycled. Never freeze pixels at bounds: held pixels are released whenever
  the tangent gradient points inward.
- Measured negative (don't redo without a new idea): see "What did not work" in README.md.
  Earlier measurements of the CCSA/augmented-Lagrangian pipeline are on branch `george-paper`.
