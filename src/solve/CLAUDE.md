# CLAUDE.md — src/solve/

↑ [src/CLAUDE.md](../CLAUDE.md) · human docs: [README.md](README.md)

LDOS, resonances and gradients of one structure, and two exact reductions to a smaller system. Read
this before touching a factorization, a gradient formula or `Condensed`.

## Context
- Entry file: `Solve.jl`. Uses `waves/` and (for `Condensed`) `design/`. Used by `optimize/`, `bounds/`.
- Cost is counted in factorizations. A pole estimate is one factorization and three solves.
- `SymmetryReduced`, `Restricted` and `Condensed` are themselves wave problems: they implement the
  interface, so generic code runs on them unchanged. `Solve.jl` therefore `import`s the interface
  functions, in order to add methods.
- Gradients: for a real f, `g` with `δf = Re(Σ g .* δε)`; for a holomorphic quantity (ω̂₀), its plain
  complex derivative.

## Rules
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
- Get the `ε` of a design from `material(physics, design, p)`, never from `permittivity`: they differ unless
  the field is E_z. Gradients
  come back through `material_vjp`. `CavityResult.ε` is the picture on the nodes, `material` is what was solved.
- `Condensed` is not linear in ω²: anything that solves on it must take its mass from
  `_mass_times`/`_bilinear_mass` at the frequency of the solve and add `_curvature_times` to the
  third pole solve. It is only valid on the segment from ω to ω + iΓt, so `resonance` and the
  bounds use `c.physics`, never `c.condensed`.
- Factorizations go through `_FACTORIZE[]` (`set_linear_solver!`); `pardiso.jl` is the
  other backend. Callers only use `F \ r`, with one or several right-hand sides, and
  `_eliminated` for the exterior's Schur complement.
- A backend is a callable `(A, F_old; dense_block) -> F`; the Pardiso one also has its own `_eliminated` (a partial
  factorization returns the Schur complement), which halves the set-up of `condense` or better: 1.2 s instead of 19 s in 3D at
  resolution 20. With UMFPACK nine tenths of that time are the solves for the rim's columns. `_eliminated` returns what its next
  call takes as `old`; `_discard` it after the last one, or Pardiso's memory leaks.
- Pardiso factors only the lower triangle: it relies on A = Aᵀ (invariant 3). Its internal
  iterative refinement runs only when it had to perturb a pivot.
- `set_linear_solver!(:pardiso)` sets BLAS to one thread: with MKL's threads on top of
  OpenBLAS's, the same runs were 3× slower.
- UMFPACK stays the default: Pardiso takes every core, and needs MKL (x86-64 Linux or Windows). Import only
  the names needed from it: it exports `solve`.
- `averaged_ldos` and the pole objective evaluate at a *complex* frequency: keep frequencies
  generic (`Number`), never `Real`.
- `SymmetryReduced` (symmetry_reduced.jl): `ε` keeps its full-grid length (`parameter_length`), while
  fields, sources and systems have `system_size`. Use `system_size` for anything that sizes a
  field vector. `CavityProblem` stores the source reduced, and `CavityResult.resonance.u` is
  expanded back to the full grid. `SymmetryReduced(prob, P)` works for any physics with a
  diagonal mass, and for `Maxwell3D`. With `fixed_stiffness(prob) == false` (TE, acoustics, elasticity) K(ε) is
  reduced as PᵀK(ε)P into a fixed pattern on every call. Vector fields use a signed P
  (`signed_orbit_map`). `_symmetry_reduced` (src/optimize/problem.jl) keeps the products of the design's symmetries that the
  source shares, up to a sign, so the field can have fewer symmetries than the design.

## Tests that guard this
`test/test_gradients.jl` (LDOS, pole, `_solve_in_span`, condensed against full),
`test/test_symmetry_reduction.jl` (reduced against full grid), `test/test_resonance.jl` (against a dense
eigensolver), `test/test_solvers.jl` (UMFPACK and Pardiso).

## Common changes
- **New linear solver:** a file here that defines `_factorizer(::Val{:name}, threads)`, as `pardiso.jl` does.
  Do not call a solver directly.
- **New quantity with a gradient:** build it from `_bilinear_vjp` terms so that every wave type and the
  condensed problem get it for free, then add a finite-difference test.
