# CLAUDE.md — ext/

↑ [root CLAUDE.md](../CLAUDE.md) · human docs: [README.md](README.md)

Optional code that loads only with another package. Today: Pardiso, a faster solver.

## Context
- Julia loads an extension when its package is imported; `Project.toml` lists them under `[extensions]`.
- The core works fully without them.

## Rules
- Extensions plug into a hook the core defines (`_factorizer(::Val{backend}, threads)` in
  `src/solve/linear_solver.jl`); the core never imports them. A backend is a callable `(A, F_old) -> F`; the
  Pardiso one also has its own `_eliminated` (a partial factorization returns the Schur
  complement), which halves the set-up of `condense` or better.
- Pardiso factors only the lower triangle: it relies on A = Aᵀ (invariant 3). Its internal
  iterative refinement runs only when it had to perturb a pivot.
- `set_linear_solver!(:pardiso)` sets BLAS to one thread: with MKL's threads on top of
  OpenBLAS's, the same runs were 3× slower.
- `__init__` selects Pardiso on load when `Sys.CPU_THREADS > 1`: loading the package is the
  opt-in. Tests that compare against UMFPACK must select it explicitly.
- Tests live in `test/test_solvers.jl` (Pardiso is a test dependency).
