# CLAUDE.md — src/

↑ [root CLAUDE.md](../CLAUDE.md) · human docs: [README.md](README.md)

- Include order in `TopologyOptimizationHelper.jl` matters: grid → physics → design → solve
  → optimize → references.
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
