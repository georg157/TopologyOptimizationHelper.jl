# CLAUDE.md — cpp/

↑ [root CLAUDE.md](../CLAUDE.md) · human docs: [README.md](README.md)

A trial port of the 2D scalar LDOS and its gradient. Nothing in the Julia package uses it, and CI does not run it.

## Rules
- Same discretization, conventions and argument order as `src/grid/`, `src/waves/` and `src/solve/ldos.jl`. K is complex
  symmetric (transpose, not adjoint), and gradients follow δL = Re(Σ g δε).
- Every new function needs values from Julia in [`reference.jl`](reference.jl), and every gradient a finite-difference test.
- Only `src/uriel.cpp` includes `umfpack.h`: a change of solver stays inside `ScalarHelmholtz::Matrix`.

## Tests
`make test-cpp`: agreement with Uriel.jl to a relative 10⁻¹⁰, and central differences of the gradient in ε and ω. Rerun
`reference.jl` only when the discretization in Julia changes.
