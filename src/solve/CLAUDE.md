# CLAUDE.md — src/solve/

↑ [src/CLAUDE.md](../CLAUDE.md) · human docs: [README.md](README.md)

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
- `Condensed` is not linear in ω²: anything that solves on it must take its mass from
  `_mass_times`/`_bilinear_mass` at the frequency of the solve and add `_curvature_times` to the
  third pole solve. It is only valid on the segment from ω to ω + iΓt, so `resonance` and the
  bounds use `c.physics`, never `c.condensed`.
- Factorizations go through `_FACTORIZE[]` (`set_linear_solver!`); the Pardiso extension
  (ext/) swaps it in. Callers only use `F \ r`, with one or several right-hand sides, and
  `_eliminated` for the exterior's Schur complement.
- `averaged_ldos` and the pole objective evaluate at a *complex* frequency: keep frequencies
  generic (`Number`), never `Real`.
- `SymmetryReduced` (symmetry_reduced.jl): `ε` keeps its full-grid length (`parameter_length`), while
  fields, sources and systems have `system_size`. Use `system_size` for anything that sizes a
  field vector. `CavityProblem` stores the source reduced, and `CavityResult.resonance.u` is
  expanded back to the full grid. `SymmetryReduced(prob, P)` works for any physics with a
  diagonal mass. With `fixed_stiffness(prob) == false` (TE, acoustics, elasticity) K(ε) is
  reduced as PᵀK(ε)P into a fixed pattern on every call. Vector fields use a signed P
  (`signed_orbit_map`); `_orbits` gives each physics' orbits, and `_symmetry_reduced` picks
  the parity off the source, or solves on the full grid when the source has none.
