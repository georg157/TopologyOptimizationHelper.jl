# `solve/`: LDOS, resonances and gradients of one structure

↑ [`src/`](../README.md)

For a given material `ε`, this layer computes the LDOS, the resonance and its Q, and their derivatives with
respect to `ε`. The search over designs is in [`optimize/`](../optimize/README.md).

## Definitions

- **LDOS.** `Im(b†v)`, where `A(ω) v = b`, `A = K − ω²M` and `b` is the source. It is proportional to the power the
  source delivers. Dividing by its value in vacuum gives the enhancement.
- **Resonance.** `K u = ω₀² M u` with complex ω₀, and `Q = Re ω₀ / (−2 Im ω₀)`.
- **Cost.** A solve is one sparse factorization, which dominates, and one back-substitution. All costs in this
  package are counted in factorizations.
- **Adjoint.** `A` equals its transpose, so for a real source the field `v` is its own adjoint and gives the
  gradient with respect to every node without another solve.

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
([below](#pardiso)).

## Files

| file | contents |
|---|---|
| [`Solve.jl`](Solve.jl) | the module, its imports and exports |
| [`ldos.jl`](ldos.jl) | `ldos` and its gradient; the LDOS averaged over a bandwidth |
| [`pole.jl`](pole.jl) | the resonance that the source excites near ω, from three solves and no eigensolve |
| [`resonance.jl`](resonance.jl) | `resonance`: the exact mode nearest a frequency; `quality_factor` |
| [`linear_solver.jl`](linear_solver.jl) | `set_linear_solver!`: UMFPACK, or [Pardiso](#pardiso) |
| [`pardiso.jl`](pardiso.jl) | the Pardiso solver, loaded only together with Pardiso |
| [`symmetry_reduced.jl`](symmetry_reduced.jl) | restriction to symmetric fields |
| [`condense.jl`](condense.jl) | elimination of the unknowns that the design does not touch |
| [`restricted.jl`](restricted.jl) | a problem on part of its unknowns, used by `condense.jl` |

## Pardiso

UMFPACK, which comes with Julia, is the default solver. MKL Pardiso is optional: a multithreaded, complex-symmetric LDLᵀ for x86-64
processors. Importing it selects it on a multi-core machine:

```julia
using TopologyOptimizationHelper; import Pardiso
set_linear_solver!(:pardiso; threads = 4)    # set_linear_solver!(:umfpack) to go back
```

Measured on 2D problems (one optimization, 4 threads): factorizations 6× faster than
UMFPACK at 22 500 and 90 000 unknowns, and whole `optimize_gray` runs at res 30 about 3×
faster. Single-threaded Pardiso is slower than UMFPACK (its solves are slower), so use
it with several threads, one optimization at a time.

The code is in [`pardiso.jl`](pardiso.jl). It is not part of the `Solve` module: a Julia package extension,
[`ext/TopologyOptimizationHelperPardisoExt.jl`](../../ext/TopologyOptimizationHelperPardisoExt.jl), includes it when
Pardiso is loaded. Julia looks for extensions only in `ext/`, so that stub has to stay there.

## Symmetry reduction

When the design region, the background and the source are symmetric (mirror x/y/z, C2, C4),
`CavityProblem` solves on the symmetric fields only: `PᵀKP − ω² diag(Pᵀε)`, with `P` the
orbit-copy matrix (signed for vector fields; for TE, acoustics and elasticity, K(ε) is
reduced the same way). This is exact for the LDOS of the source and for every mode the source can
excite. The reduced problem is again complex symmetric with a diagonal mass matrix, so the solvers
apply unchanged. Measured on the 2D emitter (C2v, 75 × 75 nodes): 5625 → 1444 unknowns, an evaluation
takes 11 ms instead of 40 ms, and a 300-evaluation run 3.1 s instead of 14 s. It also removes
the modes of the other symmetry classes. On the full grid, the eigenvalue nearest ω is
sometimes such a mode: the source cannot excite it, and its LDOS gradient is exactly zero.

A point source between nodes is shared among its neighbouring nodes (multilinear weights), so
a centred source stays symmetric on any grid. In 3D, three mirrors solve on 1/8 of the grid
(res 20 cube: 140 608 → 17 576 unknowns). `CavityProblem` reports when it falls back to the
full grid.

## Condensation

Only the design changes between evaluations. [`condense(problem)`](condense.jl) eliminates
every other unknown (air, PML) once: with λ = ω², `A(λ)x = b` becomes
`(A_II(λ) − Σ(λ))x = b` on the unknowns the design touches, where
`Σ(λ) = A_IE A_EE(λ)⁻¹ A_EI` does not depend on the design. The optimizers do the set-up themselves; call
`condense(problem)` to share it between runs. The reported LDOS, resonance and Q come from the
full problem. An exterior with a sharp resonance of its own near ω is not eliminated, and a
warning says so.

**One factorization per evaluation.** The factorization at ω gives the three fields behind the pole. The
field v at ω + iW, which the LDOS needs, is sought in their span. The correction
d = F⁻¹(b − A(ω + iW)v) estimates the remaining error and is added to the span until ‖d‖ ≤ √eps ‖v‖
(one or two solves). The LDOS error is second order in the field error, because A = Aᵀ and the projection
is Galerkin, so it is then at round-off. If the measured convergence rate shows that 8 directions
would not suffice (a wide window: 5–20 % of evaluations), A(ω + iW) is factorized instead. The choice
changes the cost of an evaluation and not its result.

**Measured** time per evaluation (3D: cube, three mirrors, Pardiso on 4 threads; 2D: two mirrors,
UMFPACK). LDOS and gradient agree with the full problem to 1e-7 or better:

| | unknowns | set-up | random design | finished design |
|---|---|---|---|---|
| 2D, res 40 | 6 400 → 1 600 | 0.3 s | 40 → 11 ms | |
| 3D, res 10 | 10 350 → 1 078 | 6 s | 0.15 → 0.019 s | |
| 3D, res 14 | 28 224 → 3 100 | 6–10 s | 0.74 → 0.15 s | 0.43 → 0.09 s |
| 3D, res 20 | 81 900 → 8 428 | 35 s | 3.5 → 0.81 s | 2.7 → 0.47 s |

A random design has a wide window and needs the second factorization; a finished one does not.
