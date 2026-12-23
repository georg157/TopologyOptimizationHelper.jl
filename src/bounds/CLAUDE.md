# CLAUDE.md — src/bounds/

↑ [src/CLAUDE.md](../CLAUDE.md) · human docs: [README.md](README.md)

- `ldos_bound` (bound.jl): any dual-feasible κ is a valid bound, so a non-converged dual
  is still correct, only loose. Never return a value from an infeasible κ (H not negative
  definite). The linear term is `conj(-im*ω̃^2) .* conj.(w)`: the sign was once wrong and the
  "bound" then fell below optimized designs, so `test/test_bounds.jl` checks it against designs.
