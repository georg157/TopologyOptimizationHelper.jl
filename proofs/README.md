# proofs/: what the optimizer guarantees

This directory states what `optimize_binary` (and `optimize_grey`, `lbfgs_box` inside it)
provably does. Each claim is written in plain mathematics below and checked by the Lean 4 proof in
[Guarantees.lean](Guarantees.lean). It uses core Lean only, so it checks in under a second:

    lean proofs/Guarantees.lean          # Lean version: see lean-toolchain

Summary:

| Claim | Status |
|---|---|
| 1. Every run terminates, with at most B stages for a budget of B factorizations | proven (Lean) |
| 2. No design is revisited: neither a line-search iterate nor a best binary design | proven (Lean) |
| 3. No stalling: only finitely many steps can make a large gain | proven (Lean) |
| 3′. Iterates approach a stationary point (gradient → 0) | standard theory, cited, under assumptions |
| 4. The global maximum is reached | **not claimed** (see the end) |

## Setting

The design is `p ∈ [0,1]ⁿ`. A *stage* maximizes `f(p) = log L(p)`, the log-LDOS of
`PoleObjective`, with `lbfgs_box`. `optimize_binary` alternates gray stages (tanh projection) and
binary stages (exact step projection). It keeps the best binary design under the score
`(resonant, L)`. Here "resonant" means the resonance lies within its own linewidth of ω. The
score is ordered lexicographically: any resonant design beats any non-resonant one. The budget
`B` counts factorizations.

## Theorem 1 (termination)

*Every run of `optimize_binary` with budget `B` ends, after at most `B` stages.*

**Proof.** Each stage costs at least one factorization: it begins by factorizing its starting
point with a fresh objective. A stage starts only while fewer than `B` factorizations have been
used. So the quantity `B − used` is a natural number that strictly decreases with every stage,
and there can be at most `B` stages. Inside a stage every loop is bounded:
- the line search's bracketing phase takes at most 60 trials, and its zoom phase at most 30;
- the retraction takes at most 20 Newton steps;
- each L-BFGS iteration either accepts a step to a new point, which costs a factorization, or
  fails, and two failures in a row end the stage.

Lean: `stages_le` (the definition of `stages` is accepted only because it terminates). ∎

## Theorem 2 (no bouncing)

*(a) Within a stage, every accepted line-search point has a strictly higher objective than the
previous one. Hence no iterate repeats. (b) The successive best binary designs of
`optimize_binary` have strictly increasing scores. Hence no design repeats.*

**Proof.** Both parts follow from one lemma: if `s₀, s₁, …` satisfies `sₖ ≺ sₖ₊₁` for a strict
order `≺` (transitive and irreflexive), then `sᵢ ≺ sⱼ` for all `i < j`. By induction on `j`,
irreflexivity then gives `sᵢ ≠ sⱼ`. If two designs `dᵢ = dⱼ` had `i < j`, their scores would be
equal, which is impossible.
- (a) The line search accepts a point `z` only if `f(z) ≥ f(x) + c₁ gᵀ(z − x)` (sufficient
  increase) **and** `f(z) > f(x)` (strict increase; the second test matters only where clamping to
  the box makes the predicted change nonpositive). So accepted iterates strictly increase `f`.
- (b) The cycle continues only when a binary stage scores strictly higher than the best so far.
  The final stage replaces the best only on a strict increase. The lexicographic order on
  `(resonant, L)` is a strict order (Lean: `lexLt_trans`, `lexLt_irrefl`).

Lean: `chain`, `no_revisit`, `binary_designs_distinct`. ∎

*What this does and does not exclude.* The objective follows the resonance the source excites
most, and that resonance can change during a run. Theorem 2 says it can change only along
strictly improving steps. The optimizer can therefore never cycle back to an earlier design or
oscillate between two of them. It can still move from one mode to a better one.

## Theorem 3 (no stalling: finitely many large steps)

*Suppose `f` is bounded above by `U` and every accepted step gains at least `dₖ ≥ 0`. Then for
every `ε > 0`, at most `(U − f(p₀))/ε` steps gain `ε` or more, however long the run.*

**Proof.** The gains telescope: `f(pₙ) ≥ f(p₀) + d₀ + … + dₙ₋₁`, and `f(pₙ) ≤ U`, so the sum of
all gains is at most `U − f(p₀)`. Each step that gains at least `ε` adds at least `ε` to this sum.
∎

Here `dₖ = c₁ |gₖᵀ(pₖ₊₁ − pₖ)|` is the gain that sufficient increase guarantees. `U` exists:
`ldos_bound` gives a rigorous upper bound on the LDOS of every structure in the design region,
so `f ≤ log U`. Consequently `|gₖᵀ(pₖ₊₁ − pₖ)| → 0`. The iteration cannot keep taking large
uphill steps forever: it must slow down, and it does so only where the gradient along its steps
vanishes.

Lean: `telescope`, `finitely_many_large_steps`. The Lean statements use integers, because core
Lean has no real numbers (Mathlib would add them). The proof uses only addition, order and
induction, so it holds unchanged in any ordered field, including ℝ.

## 3′. Convergence to a stationary point (cited, not formalized)

Theorem 3 controls the gain along each step. To conclude that the gradient itself vanishes, the
standard argument is Zoutendijk's theorem (Nocedal & Wright, *Numerical Optimization*, Thm 3.2).
With strong-Wolfe steps, it gives `Σ cos²θₖ ‖gₖ‖² < ∞`, where `θₖ` is the angle between the step
and the gradient. If `cos θₖ` stays bounded away from 0, then `‖gₖ‖ → 0`. `lbfgs_box` supplies the
ingredients:
- the strong-Wolfe line search;
- curvature pairs kept only when `sᵀy > 0`;
- a fallback to steepest ascent on the free variables whenever the quasi-Newton direction is not
  uphill;
- a memory reset after a failed line search.

The assumptions are stronger than the code can promise everywhere:
- the gradient must be Lipschitz, which fails where the dominant pole switches;
- the curvature pairs must stay well conditioned;
- the theorem as stated is for unconstrained problems; with the box `[0,1]ⁿ` the analogous result
  uses the projected gradient.

So 3′ is the expected behaviour on smooth stretches, not a theorem about every run.

## What is not claimed: the global maximum

Maximizing over binary designs is NP-hard in general, so no efficient algorithm can guarantee
the global maximum. The accepted practice is a local optimizer plus a certificate of distance
from optimality. `ldos_bound` returns `U ≥ max L` over all structures, so a design with LDOS `L`
is provably within a factor `U/L` of the global maximum (measurements: src/README.md, "How tight is
it?"). An exact global optimum would need branch and bound on these bounds, at exponential
worst-case cost.
