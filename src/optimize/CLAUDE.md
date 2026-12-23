# CLAUDE.md — src/optimize/

↑ [src/CLAUDE.md](../CLAUDE.md) · human docs: [README.md](README.md)

The problem, the objective and the search. Read this before changing anything that decides which design is
tried next. Most obvious variants have already been measured; see "What did not work" in README.md.

## Context
- Entry file: `Optimize.jl`. Uses every layer above. Used by `bounds/`.
- Call chain: `optimize_binary` → `_climb_and_ridge` (one stage: climb, then ridge) → `lbfgs_box` →
  `PoleObjective` (value and gradient) and `retract` (back onto the target frequency).
- `δ = Re ω̂₀ − ω` is the detuning, `Γ = −Im ω̂₀` the half-width. "On the ridge" means |δ| ≤ Γ.
- `maxeval` counts pole solves over all stages. Compare methods at equal counts.
- Outcomes are chaotic: a change at round-off can end in another cavity. One seed proves nothing.

## Rules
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
- One start only. Running several and keeping the best is not an improvement of the algorithm.
- A new constant is a cost. Prefer a rule that follows from the design (as the stage-leaving rule does)
  over a number that was tuned.

## Tests that guard this
`test/test_optimize.jl` (outcomes with a margin), `test/test_gradients.jl` (objective, tangent, retraction,
leave rule). `proofs/README.md` states what must stay true: runs end, no accepted iterate repeats within one
`lbfgs_box` run, and the successive best binary designs are distinct.

## Common changes
- **Changing the search:** read "What did not work" in README.md first. Then compare with the current code
  on at least 12 seeds per case (source centred and off-centre, 2D and 3D), at equal pole solves and at
  several filter radii. Report the geometric mean ratio, its error and the number of wins, and record a
  negative result in README.md too.
- **Changing the stage loop or the line search:** check that the theorems in `proofs/` still hold.
