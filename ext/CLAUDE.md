# CLAUDE.md — ext/

↑ [root CLAUDE.md](../CLAUDE.md) · human docs: [README.md](README.md)

- Extensions plug into a hook the core defines (`_factorizer(::Val{backend}, threads)` in
  `src/solve.jl`); the core never imports them.
- Pardiso factors only the lower triangle: it relies on A = Aᵀ (invariant 3). Its internal
  iterative refinement is off because `ShiftedSolver.solve` refines to its own target.
- `set_linear_solver!(:pardiso)` sets BLAS to one thread: with MKL's threads on top of
  OpenBLAS's, the same runs were 3× slower.
- Tests live in `test/test_solvers.jl` (Pardiso is a test dependency).
