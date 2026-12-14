# CLAUDE.md — src/

↑ [root CLAUDE.md](../CLAUDE.md) · human docs: [README.md](README.md)

- Include order in `TopologyOptimizationHelper.jl` matters: grid → physics → design → solve
  → optimize → references.
- `ScalarHelmholtz.system_matrix` writes into a copy of `K.nzval` at cached diagonal
  positions, which keeps the sparsity pattern fixed. Keep it that way: Phase 1 reuses
  the symbolic LU factorization.
- `resonance` with `u_prev` must not start Arnoldi from the exact previous eigenvector (a
  1-dimensional invariant subspace hides other modes). A generic component is mixed in.
- `evaluate!` caches by exact equality of `p`, and objective and constraint share one
  evaluation. Never mutate evaluator state from inside `evaluate!` except the cache and history.
- When adding exports, update the export block and add a docstring. Aqua checks for
  undefined exports, and JET checks inference (avoid captured variables that are reassigned:
  they become `Core.Box`).
- Any new differentiable map needs a test in `test/test_gradients.jl`.
