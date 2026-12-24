# `proofs/`: properties of the optimizer and the matrices

↑ [Repository root](../README.md)

This directory states what `optimize_binary` (and `optimize_gray`, `lbfgs_box` inside it)
provably does. Each claim is written in plain mathematics below, and its mathematical core is checked by the Lean 4
proof in [Guarantees.lean](Guarantees.lean). Lean checks a model of the algorithm, not the Julia code: that the code
matches the model is argued here in words. The proof uses core Lean only, so it checks in under a second:

    lean proofs/Guarantees.lean          # Lean version: see lean-toolchain
    lean proofs/Symmetry.lean            # Theorem 5, at the end

Summary:

| Claim | Status |
|---|---|
| 1. Every run terminates, with at most B stages for a budget of B ≥ 1 pole solves | stage count proven (Lean); inner loops argued below |
| 2. No accepted iterate repeats within one run of `lbfgs_box`, and no best binary design repeats | proven (Lean) |
| 3. Only finitely many steps can make a large gain, if the objective is bounded above | proven (Lean) |
| 3′. Iterates approach a stationary point (gradient → 0) | standard theory, cited, under assumptions |
| 4. The global maximum is reached | **not claimed** (see below) |
| 5. The matrices can be made symmetric with a PML in any coordinates, in 1D, 2D and 3D | matrix part proven (Lean); derivation below |

## Setting

The design is `p ∈ [0,1]ⁿ`. A *stage* maximizes `f(p) = log L(p)`, the log-LDOS of
`PoleObjective`, with one or two runs of `lbfgs_box`: the climb, then the ridge.
`optimize_binary` repeats passes of a gray stage (tanh projection), ramp stages (sharper) and a binary
stage (exact step projection). It keeps the best binary design under the score
`(on target, f)`. Here "on target" means `|Re ω̂₀ − ω| ≤ Γ`, with `Γ = −Im ω̂₀`. The score is ordered
lexicographically: any design on target beats any design off target. The budget `B` (`maxeval`) counts pole
solves, each one factorization.

## Theorem 1 (termination)

*Every run of `optimize_binary` with budget `B ≥ 1` ends, after at most `B` stages.*

**Proof.** Each stage costs at least one pole solve: it begins at its starting point with a
fresh objective. A stage starts only while fewer than `B` pole solves have been used. So the
quantity `B − used` is a natural number that strictly decreases with every stage, and there can
be at most `B` stages. Inside a stage every loop is bounded:
- the line search's bracketing phase takes at most 60 trials, and its zoom phase at most 30;
- the retraction takes at most 20 Newton steps;
- each L-BFGS iteration either accepts a new point or fails, and two failures in a row end the run of `lbfgs_box`. Only the last
  point solved is cached and accepted points differ (Theorem 2), so two accepted steps in a row cost at least one pole solve.

Lean: `stages_le` (the definition of `stages` is accepted only because it terminates). It covers the count of stages; the
bounds on the inner loops are read off the code. The last retraction may run past the budget by a few solves. ∎

## Theorem 2 (no revisits)

*(a) Within one run of `lbfgs_box`, every accepted line-search point has a strictly higher objective than the
previous one. Hence no accepted iterate repeats. (b) The successive best binary designs of
`optimize_binary` have strictly increasing scores. Hence no design repeats.*

**Proof.** Both parts follow from one lemma: if `s₀, …, s_N` satisfies `sₖ ≺ sₖ₊₁` for a strict
order `≺` (transitive and irreflexive), then `sᵢ ≺ sⱼ` for all `i < j`. By induction on `j`,
irreflexivity then gives `sᵢ ≠ sⱼ`. If two designs `dᵢ = dⱼ` had `i < j`, their scores would be
equal, which is impossible.
- (a) The line search accepts a point `z` only if `f(z) ≥ f(x) + c₁ gᵀ(z − x)` (sufficient
  increase) **and** `f(z) > f(x)` (strict increase; the second test matters only where clamping to
  the box makes the predicted change nonpositive). So accepted iterates strictly increase `f`.
- (b) A pass, finished or cut short by the budget, replaces the best design only when its binary design scores strictly higher.
  So does the final stage. The lexicographic order on
  `(on target, f)` is a strict order (Lean: `lexLt_trans`, `lexLt_irrefl`).

Lean: `chain`, `no_revisit`, `binary_designs_distinct`. ∎

*What this does and does not exclude.* The objective follows the resonance the source excites
most, and that resonance can change during a run. Theorem 2 says that within a run of
`lbfgs_box` it can change only along strictly improving steps, so the run cannot oscillate between two designs.
It can still move from one mode to a better one. Three things are not excluded: a rejected trial point may be tried again; the
retraction that starts the ridge may lower the objective; and a new pass, whose gray stage maximizes a different function,
may pass through a design seen before.

## Theorem 3 (finitely many large steps)

*Suppose `f` is bounded above by `U` and every accepted step gains at least `dₖ ≥ 0`. Then for
every `ε > 0`, at most `(U − f(p₀))/ε` steps have `dₖ ≥ ε`, however long the run.*

**Proof.** The gains telescope: `f(pₙ) ≥ f(p₀) + d₀ + … + dₙ₋₁`, and `f(pₙ) ≤ U`, so the sum of
all gains is at most `U − f(p₀)`. Each step that gains at least `ε` adds at least `ε` to this sum.
∎

Here `dₖ = max(0, c₁ gₖᵀ(pₖ₊₁ − pₖ))` is the gain that sufficient increase guarantees. (Clamping to the box can make the
predicted change negative; strict increase then still gives `dₖ = 0`.) If a run could continue forever, `dₖ → 0` would follow: the steps
or the slope along them would have to vanish.

**The bound `U` is an assumption.** In double precision one always exists, because a non-finite LDOS is rejected, so
`f < 710`, the logarithm of the largest number. That is far too large to be useful. `ldos_bound` gives a physical bound, but for
`ScalarHelmholtz` only and for one fixed frequency window. The window of `f` changes with the design, so a single call to
`ldos_bound` does not bound `f` along a whole run. For a lossless material at a single frequency there is no finite physical bound.

Lean: `telescope`, `finitely_many_large_steps`. They are stated for any ordered additive group, which includes ℝ.
Round-off in the computed gains is not modelled.

## 3′. Convergence to a stationary point (cited, not formalized)

Theorem 3 controls the gain along each step. To conclude that the gradient itself vanishes, the
standard argument is Zoutendijk's theorem (Nocedal & Wright, *Numerical Optimization*, Thm 3.2).
With steps that satisfy the Wolfe conditions, it gives `Σ cos²θₖ ‖gₖ‖² < ∞`, where `θₖ` is the angle between the step
and the gradient. If `cos θₖ` stays bounded away from 0, then `‖gₖ‖ → 0`. `lbfgs_box` supplies the
ingredients:
- a line search that aims for the strong-Wolfe conditions (it can return a point with sufficient increase only, when it reaches
  the bounds or its trial limit);
- curvature pairs kept only when `sᵀy > 0`;
- a fallback to steepest ascent on the free variables whenever the quasi-Newton direction is not
  uphill;
- a memory reset after a failed line search.

The assumptions are stronger than the code can promise everywhere:
- the gradient must be Lipschitz, which fails where the dominant pole switches;
- the curvature pairs must stay well conditioned;
- the theorem as stated is for unconstrained problems; with the box `[0,1]ⁿ` the analogous result
  uses the projected gradient.

So 3′ is the expected behavior on smooth stretches, not a theorem about every run.

## Not claimed: the global maximum

Maximizing over binary designs is NP-hard in general, so no efficient algorithm can guarantee
the global maximum. The accepted practice is a local optimizer plus a certificate of distance
from optimality. For `ScalarHelmholtz`, `ldos_bound` returns `U ≥ max L` at the target frequency over all structures, so a design with LDOS `L`
is provably within a factor `U/L` of the global maximum (measurements: [`src/bounds/`](../src/bounds/README.md),
"Tightness"). An exact global optimum would need branch and bound on these bounds, at exponential
worst-case cost.

## Theorem 5 (symmetric matrices in any coordinates)

*Take the Helmholtz or Maxwell equations with reciprocal materials (`ε = εᵀ`, `μ = μᵀ`) and a PML, in 1D, 2D or 3D, in any smooth
coordinates `q` with `det F ≠ 0` inside the domain. They have a discretization with a complex symmetric matrix. For the Helmholtz
equation a diagonal rescaling keeps the mass matrix `diag(ε)`, the resonances and the LDOS.*

This extends Appendix B of [Optics Express 34(5), 7629](https://doi.org/10.1364/OE.585517), which treats Cartesian coordinates.

**Proof, from the equation to the matrix (in words).** A PML is a complex change of coordinates, so it and the polar, spherical or other
coordinates are one map `q ↦ x̃(q)`. Let `F = ∂x̃/∂q`, `V = det F` and `g = FᵀF`, with the plain transpose. By the chain rule

    ∇̃²u = V⁻¹ Σₐᵦ ∂ₐ ( V (g⁻¹)ₐᵦ ∂ᵦ u ).

Multiply by `V v` and integrate by parts. This gives `∫ Σₐᵦ ∂ₐv V(g⁻¹)ₐᵦ ∂ᵦu dq`, in which `u` and `v` can trade places because `g⁻¹` is
symmetric. The boundary terms vanish: the field is zero at a wall, a periodic axis has no ends, and at `r = 0` or at the poles of a
sphere the face has no area (`V g⁻¹ = 0` there). Differences on the links between nodes, a matrix `D`, turn the integral into `Dᵀ W D`. `W`
holds the values of `V g⁻¹`. In orthogonal coordinates it is diagonal, with entries `V/sₐ²` where `sₐ` is the length of a unit step along
axis `a`. Otherwise it couples the axes, and is symmetric if `D` takes all differences around one point together. For Maxwell's equations
`D` is the curl, and with `J = F⁻¹` the materials become `J ε Jᵀ / det J` and `J μ Jᵀ / det J`, symmetric again.

**Proof, for the matrices (Lean).** The discretized `−∇̃²` is `A = V⁻¹ Dᵀ W D`, not symmetric because of `V⁻¹`.
- `Dᵀ W D` is symmetric whenever `W` is (`form_symmetric`). Multiplying the equation by `V` is therefore enough; `ε` becomes `V ε`. In
  Cartesian coordinates this is the paper's UPML operator (`cartesian_weight`).
- With `S = diag(√V)`, `S A S⁻¹ = S⁻¹ Dᵀ W D S⁻¹` is symmetric too (`rescale_symmetric`), and `S diag(ε) S⁻¹ = diag(ε)`
  (`rescale_diagonal`). In Cartesian coordinates this is the paper's symmetrized operator (`cartesian_rescaled`).
- `(A − ω² diag ε) e = b` holds exactly when the rescaled matrix takes `S e` to `S b` (`same_solutions`), and `∫ b e dV` does not change
  (`same_ldos`). Resonances and LDOS are the same; a mode is stored as `√V e`.
- `laplacian` computes exactly this matrix, as `GᵀG` (`code_matrix`, `gram_symmetric`).
- The transformed material `J a Jᵀ / det J` is symmetric for every Jacobian `J` (`transformed_material_symmetric`). ∎

**What it does not say.**
- Symmetric means `K = Kᵀ`, without conjugation. With a PML the matrix is not Hermitian.
- A Bloch-periodic cell has `K(k)ᵀ = K(−k)` (`form_transpose`), so it is symmetric only when `k` and `−k` are the same. Magneto-optic
  materials have `ε ≠ εᵀ` and are excluded.
- For Maxwell's equations in coordinates that are not orthogonal the mass matrix is symmetric but not diagonal.
- How fast the discretization converges and how little the PML reflects are not part of the theorem. The tests measure them.
- The package has Cartesian, polar and radial grids. The theorem says that cylindrical and spherical ones are possible, not that they exist.
