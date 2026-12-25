# CLAUDE.md — src/bounds/

↑ [src/CLAUDE.md](../CLAUDE.md) · human docs: [README.md](README.md)

Upper bounds on the LDOS of any structure in the design region. Read this before changing a sign: a wrong
one still gives plausible numbers.

## Context
- Entry file: `Bounds.jl`. Uses every layer above; nothing uses it.
- `bound.jl` builds the Green's function of the design region and scales the result; `dual.jl` minimizes
  the convex dual by Newton's method (`_newton`), on the dual itself for one cluster and with a log-det barrier for several.
- `ScalarHelmholtz` only. Cost grows as the cube of the number of design nodes.

## Rules
- `ldos_bound` (bound.jl): any dual-feasible κ is a valid bound, so a non-converged dual
  is still correct, only loose. Never return a value from an infeasible κ (H not negative
  definite). The linear term is `conj(-im*ω̃^2) .* conj.(w)`: the sign was once wrong and the
  "bound" then fell below optimized designs, so `test/test_bounds.jl` checks it against designs.

## Tests that guard this
`test/test_bounds.jl`: the bound holds for extreme, random and optimized designs; more clusters never loosen
it; exact gradient and Hessian of the dual.

## Common changes
- **Tighter constraints:** any extra constraint that every real structure obeys keeps the bound valid.
  Check it against optimized designs, not only random ones.
