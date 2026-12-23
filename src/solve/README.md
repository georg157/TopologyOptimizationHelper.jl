# `solve/` — answers for one structure

↑ [`src/`](../README.md)

Given one material `ε`, how good is it? This layer finds the LDOS, the resonance and its Q, and how each
changes with `ε`. It does not choose designs; [`optimize/`](../optimize/README.md) does.

## Ideas to know

- **LDOS.** Drive the structure with a source `b` at frequency ω: solve `A(ω) v = b` with
  `A = K − ω²M`. The LDOS is `Im(b†v)`, how much power the source gives off. Divide by the same number
  in empty space to get the enhancement.
- **Resonance.** A field that rings by itself: `K u = ω₀² M u`. Its frequency ω₀ is complex, because the
  field leaks away. `Q = Re ω₀ / (−2 Im ω₀)`.
- **Factorization.** Solving with a sparse matrix means factorizing it once, which is slow, then
  back-substituting, which is fast. All costs in this package are counted in factorizations.
- **Adjoint.** Because `A` equals its transpose, the field `v` also gives the gradient with respect to
  every pixel at once. No extra solve is needed for a real source.

## Example

```julia
using TopologyOptimizationHelper
using TopologyOptimizationHelper.Solve: vacuum_ldos

ω = 2π
grid = Grid((3.0, 3.0); resolution = 20)
wave = ScalarHelmholtz(grid; ω_pml = ω)
source = point_source(grid, center(grid))
ε = 1 .+ 5 .* vec(ball_mask(grid, 0.6))               # a disc of ε = 6
ldos(wave, ε, ω, source) / vacuum_ldos(wave, ω, source)
mode = resonance(wave, ε, ω)                          # the resonance nearest ω
mode.ω, quality_factor(mode)
```

For more speed, `import Pardiso` switches every factorization to a multithreaded solver
([`ext/`](../../ext/README.md)).

## Files

| file | contents |
|---|---|
| [`Solve.jl`](Solve.jl) | the module: what it uses and offers |
| [`ldos.jl`](ldos.jl) | `ldos` and its gradient; the LDOS averaged over a bandwidth |
| [`pole.jl`](pole.jl) | the resonance the source sees near ω, in three solves and with no eigensolve |
| [`resonance.jl`](resonance.jl) | `resonance`: the exact mode nearest a frequency; `quality_factor` |
| [`linear_solver.jl`](linear_solver.jl) | `set_linear_solver!`: UMFPACK, or Pardiso from [`ext/`](../../ext/README.md) |
| [`symmetry_reduced.jl`](symmetry_reduced.jl) | symmetric fields only |
| [`condense.jl`](condense.jl) | only the unknowns the design touches |
| [`restricted.jl`](restricted.jl) | a problem on part of its unknowns, used by `condense.jl` |

## Smaller problem 1: symmetry

When the design region, the background and the source are symmetric (mirror x/y/z, C2, C4),
`CavityProblem` solves on the symmetric fields only: `PᵀKP − ω² diag(Pᵀε)`, with `P` the
orbit-copy matrix (signed for vector fields; for TE, acoustics and elasticity, K(ε) is
reduced the same way). This is exact for the LDOS of the source and for every mode the source can
excite. It is again complex symmetric with a diagonal mass matrix, so nothing downstream
changes. Measured on the 2D emitter (C2v, 75 × 75 nodes): 5625 → 1444 unknowns, an evaluation
takes 11 ms instead of 40 ms, and a 300-evaluation run 3.1 s instead of 14 s. It also removes
the modes of the other symmetry classes. On the full grid, the eigenvalue nearest ω is
sometimes such a mode: the source cannot excite it, and its LDOS gradient is exactly zero.

A point source between nodes is shared among its neighbouring nodes (multilinear weights), so
a centred source stays symmetric on any grid. In 3D, three mirrors solve on 1/8 of the grid
(res 20 cube: 140 608 → 17 576 unknowns). `CavityProblem` reports when it falls back to the
full grid.

## Smaller problem 2: condensation

Only the design changes between evaluations. [`condense(problem)`](condense.jl) eliminates
every other unknown (air, PML) once: with λ = ω², `A(λ)x = b` becomes
`(A_II(λ) − Σ(λ))x = b` on the unknowns the design touches, where
`Σ(λ) = A_IE A_EE(λ)⁻¹ A_EI` never changes. Every objective
runs on this system with one factorization per evaluation, at ω: it gives the three fields
behind the pole, and the field v at ω + iW for the LDOS is sought in their span. The correction
d = F⁻¹(b − A(ω + iW)v) measures what is missing; it joins the span until ‖d‖ ≤ √eps ‖v‖ (one or
two solves). The LDOS error is second order in the field error, because A = Aᵀ and the projection
is Galerkin, so it is then at round-off: whether an evaluation takes one factorization or two
changes its cost, not its result. Two are taken when the measured convergence rate says that the
corrections would not get there in 8 directions (a wide window: 5–20 % of evaluations). The optimizers do the set-up themselves; call
`condense(problem)` to share it between runs. The reported LDOS, resonance and Q come from the
full problem. An exterior with a sharp resonance of its own near ω is not eliminated (a
warning says so). Measured time per evaluation (3D: cube, three mirrors, Pardiso on 4 threads; 2D:
two mirrors, UMFPACK). LDOS and gradient agree with the full problem to 1e-7 or better:

| | unknowns | set-up | random design | finished design |
|---|---|---|---|---|
| 2D, res 40 | 6 400 → 1 600 | 0.3 s | 40 → 11 ms | |
| 3D, res 10 | 10 350 → 1 078 | 6 s | 0.15 → 0.019 s | |
| 3D, res 14 | 28 224 → 3 100 | 6–10 s | 0.74 → 0.15 s | 0.43 → 0.09 s |
| 3D, res 20 | 81 900 → 8 428 | 35 s | 3.5 → 0.81 s | 2.7 → 0.47 s |

A random design has a wide window and needs the second factorization; a finished one does not.
