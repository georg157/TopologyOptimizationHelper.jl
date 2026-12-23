# CLAUDE.md — src/

↑ [root CLAUDE.md](../CLAUDE.md) · human docs: [README.md](README.md)

- File dependencies must stay acyclic (checked by `test/architecture.jl`). Include order
  (grid → physics → symmetry → scalar_wave → elasticity → maxwell → design → solve → condense → evaluator → algorithms → pipeline → bounds → references)
  matters only for types:
  a type must be defined before a signature or field uses it.
- `ScalarHelmholtz.system_matrix` writes into a copy of `K.nzval` at cached diagonal
  positions, which keeps the sparsity pattern fixed. Keep it that way: every factorization
  after the first reuses the symbolic analysis (`lu!`, Pardiso's numeric phase).
- **Every objective runs on the condensed problem** (`condense`, done once by `PoleObjective` and
  the optimizers). An evaluation factorizes the small system at ω for the pole; `_solve_in_span`
  then finds the field at ω + iW from the pole's fields, and a second factorization runs only
  when it returns `nothing` (wide window). `tol = √eps` is what makes the two ways agree to
  round-off in the LDOS (its error is second order): test the correction F⁻¹r, never the residual,
  which a sharp mode nearby amplifies. Both factorizations share one object (same
  pattern: symbolic analysis is reused). `o.last` keeps the last pole, not the factorization.
- `Condensed.inner` holds only the kept unknowns (`Restricted`) when K is fixed and M linear in ε
  (`_mass_map`); a new physics of that kind should define `_mass_map` to get it.
- A factorization of a condensed matrix passes `dense_block = true` (`_factor(::Condensed, ...)`):
  Pardiso then orders by minimum degree, 1.2–2× faster there and 2× slower on full grids.
- `optimize_binary` compares passes by the objective. The exact resonance on the whole grid costs
  two full factorizations, so `_report` runs once, at the end.
- `Condensed` is not linear in ω²: anything that solves on it must take its mass from
  `_mass_times`/`_bilinear_mass` at the frequency of the solve and add `_curvature_times` to the
  third pole solve. It is only valid on the segment from ω to ω + iΓt, so `resonance` and the
  bounds use `c.physics`, never `c.condensed`.
- Factorizations go through `_FACTORIZE[]` (`set_linear_solver!`); the Pardiso extension
  (ext/) swaps it in. Callers only use `F \ r`, with one or several right-hand sides, and
  `_eliminated` for the exterior's Schur complement.
- `PoleObjective` is a pure function of `p` (invariant 4): its only state is the reused
  factorization, the retraction cache and the history, none of which changes the result.
- Export only what a script needs; tests and benchmarks import internal names explicitly. When
  adding an export, update the export block and add a docstring. Aqua checks for
  undefined exports, and JET checks inference (avoid captured variables that are reassigned:
  they become `Core.Box`).
- Any new differentiable map needs a test in `test/test_gradients.jl`.
- A non-finite or non-positive LDOS raises `PrecisionLimitError`. Don't clamp or hide it.
- `DesignRegion` maps `p` (one variable per symmetry orbit) through `S` and then `W`. Code that
  needs per-node values must go through `S` (`length(design) ≠ count(mask)` with symmetry).
- `averaged_ldos` and the pole objective evaluate at a *complex* frequency: keep frequencies
  generic (`Number`), never `Real`.
- `ldos_bound` (bounds.jl): any dual-feasible κ is a valid bound, so a non-converged dual
  is still correct, only loose. Never return a value from an infeasible κ (H not negative
  definite). The linear term is `conj(-im*ω̃^2) .* conj.(w)`: the sign was once wrong and the
  "bound" then fell below optimized designs, so `test/test_bounds.jl` checks it against designs.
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
- Measured negative (don't redo without a new idea): see "Measured negative" in README.md.
  Earlier measurements of the CCSA/augmented-Lagrangian pipeline are on branch `george-paper`.
- `SymmetryReduced` (symmetry.jl): `ε` keeps its full-grid length (`parameter_length`), while
  fields, sources and systems have `system_size`. Use `system_size` for anything that sizes a
  field vector. `CavityProblem` stores the source reduced, and `CavityResult.resonance.u` is
  expanded back to the full grid. `SymmetryReduced(prob, P)` works for any physics with a
  diagonal mass. With `fixed_stiffness(prob) == false` (TE, acoustics, elasticity) K(ε) is
  reduced as PᵀK(ε)P into a fixed pattern on every call. Vector fields use a signed P
  (`signed_orbit_map`); `_orbits` gives each physics' orbits, and `_symmetry_reduced` picks
  the parity off the source, or solves on the full grid when the source has none.
- Design-dependent stiffness (ScalarWave, Elasticity2D) is a `LinearStiffness`: K(ε) = Σθ_f K_f
  with nzval = Φθ, built once. Assembly is a mat-vec, and VJPs go through Φᵀ. Gradients of
  several bilinear terms go through `_bilinear_vjp` in one pass (diagonal M needs only a.*c).
  A new physics with such a K implements `_linear_stiffness`, `_stiffness_coefficients`,
  `_coefficients_vjp`, and gets symmetry reduction and the fast path for free.
- Loading the package sets BLAS to 1 thread (`__init__`): the BLAS work is level-1 Krylov
  orthogonalization, where threads only cost (measured up to 30× on a loaded machine).
- `Maxwell3D` (maxwell.jl): the PML is UPML material tensors around an unstretched curl, so
  K = Cᵀdiag(μ̃⁻¹)C is symmetric by construction. Stretching the curl instead breaks symmetry.
