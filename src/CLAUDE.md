# CLAUDE.md — src/

↑ [root CLAUDE.md](../CLAUDE.md) · human docs: [README.md](README.md)

- File dependencies must stay acyclic (checked by `test/architecture.jl`). Include order
  (grid → physics → design → solve → evaluator → algorithms → pipeline → bounds → references)
  matters only for types:
  a type must be defined before a signature or field uses it.
- `ScalarHelmholtz.system_matrix` writes into a copy of `K.nzval` at cached diagonal
  positions, which keeps the sparsity pattern fixed. Keep it that way: Phase 1 reuses
  the symbolic LU factorization.
- `resonance` with `u_prev`: the 1-mode fast path may start from the exact reference, but
  the 4-mode rule must not (a 1-dimensional invariant subspace hides other modes), so a
  generic component is mixed in there. The fast path is only valid for overlap ≥ 1/√2.
- **One factorization per evaluation**: `evaluate!` builds one `ShiftedSolver` and every
  solve (eigen, LDOS at ω or Re ω₀, adjoints) goes through it. Don't add a second `lu`.
  KrylovKit's `tol` is *absolute*: always scale it by the right-hand side norm.
- `evaluate!` caches by exact equality of `p`, and objective and constraint share one
  evaluation. Never mutate evaluator state from inside `evaluate!` except the cache, history,
  reused factorization and solver statistics: none of these may change the result.
- When adding exports, update the export block and add a docstring. Aqua checks for
  undefined exports, and JET checks inference (avoid captured variables that are reassigned:
  they become `Core.Box`).
- Any new differentiable map needs a test in `test/test_gradients.jl`.
- Eigenvector-dependent quantities such as `:modal_ldos` must polish `u` with
  `refine_resonance` (two inverse iterations on the shared LU). The Arnoldi tolerance of 1e-8
  alone gives finite-difference mismatches of about 1e-4.
- A non-finite objective, or a non-positive one under log scaling, raises `PrecisionLimitError`.
  Don't clamp or hide it: at that point Im ω₀ is at round-off level (see src/README.md).
- `DesignRegion` maps `p` (one variable per symmetry orbit) through `S` and then `W`. Code that
  needs per-node values must go through `S` (`length(design) ≠ count(mask)` with symmetry).
- `:averaged_ldos` is evaluated at a *complex* frequency. `ShiftedSolver.σ` and the
  `resonance` shift are therefore complex-typed, and `_shift` factors A(ω + iΓ) directly. Keep
  the driven objectives (`_DRIVEN_OBJECTIVES`) free of eigensolves unless a constraint asks
  for one.
- `ldos_bound` (bounds.jl): any dual-feasible κ is a valid bound, so a non-converged dual
  is still correct, only loose. Never return a value from an infeasible κ (H not negative
  definite). The linear term is `conj(-im*ω̃^2) .* conj.(w)`: the sign was once wrong and the
  "bound" then fell below optimized designs, so `test/test_bounds.jl` checks it against designs.
- No schedules: stages end on conditions (ω inside a linewidth, the half-stage stall rule
  `_stall_rule`, convergence), never on counts; `bandwidth_continuation` gives its broad stage
  at most half the budget. Don't add knobs for stage counts, windows per stage or penalties.
  The least-squares initial multiplier in `_auglag!` replaces a stiff initial penalty.
  The binary step-up (`binarize`, `_binary`) is also a condition: the first stall of the
  main stage switches to `SubpixelProjection(Inf)`; there is no β schedule. Measured (2D,
  res 20, 2 seeds): thresholding the final gray design pushed the mode out of its linewidth
  (score 0); stepping up at the first stall gave binary designs at or above the gray value;
  stepping up only once escapes stop helping never triggered on a short budget.
- `evaluate!` may keep solver state that does not change the result beyond solver tolerance:
  the LU (symbolic reuse) and `eig_start`, the `:purcell` Arnoldi start built from the last
  evaluation's modes (measured, 2D res 30: 28 → 18 operator applications, same three modes
  in 39/39 steps). Optimizer trajectories are chaotic, so runs with and without it differ.
- Tried and measured negative (don't redo without a new idea): resolution continuation
  (coarse level to its first stall, then `transfer_design`: −7% at equal evaluations, not
  faster); CCSAQ with an L-BFGS preconditioner (NLopt then solves each subproblem with a
  nested CCSA in all n variables: >30× slower); a gentler CCSA ρ decrease than NLopt's
  hard-coded 0.1 (custom build; 0.3 and 0.5 accept more steps but end lower over 4 seeds:
  the ~50% rejected trial steps do useful step-size probing); re-escaping after a resumed
  main stage improves (centred seed 2 and two outside seeds, res 30: no gain).
- `SymmetryReduced` (physics.jl): `ε` keeps its full-grid length (`parameter_length`), while
  fields, sources and systems have `system_size`. Use `system_size` for anything that sizes a
  field vector. `CavityProblem` stores the source reduced, and `CavityResult.resonance.u` is
  expanded back to the full grid. A new physics that wants the reduction needs the same
  `PᵀKP` construction; it must stay complex symmetric.
- Mode selection defaults to `:purcell` under `:linewidth`, `:nearest` under `:equality`/`:none`,
  `:overlap` under `:above`/`:below`. Measured (2D, res 30, 12 runs): complex-distance `:nearest`
  ties a sharp detuned mode with a broad one and stalls; following one mode (`:overlap` as a
  default) collapsed runs; "best covering" (detuning/linewidth) was worse everywhere. See the
  `MODE_SELECTIONS` docstring before changing this.
- Under `:linewidth` the linewidth is the tolerance (`constraint_tol` is ignored). A finite
  objective below the round-off floor (−Im ω₀ < 100 eps |ω₀|) still raises
  `PrecisionLimitError`: with a linear objective nothing else would catch it.
