# TopologyOptimizationHelper.jl — paper code

[![CI](https://github.com/georg157/TopologyOptimizationHelper.jl/actions/workflows/CI.yml/badge.svg)](https://github.com/georg157/TopologyOptimizationHelper.jl/actions/workflows/CI.yml)

The code of **Eigenvalue-accelerated LDOS optimization of high-Q optical resonances**,
Optics Express 34(5), 7629 (2026), arXiv:2511.16643:
maximize the local density of states (LDOS) at a resonance's own frequency Re ω₀, with the
resonance kept at the target frequency by an inequality constraint, in 1D and 2D, with
NLopt's CCSAQ. This is release `paper-v1`: the paper's algorithm with structure, tests and bug
fixes added. The code exactly as published is commit
[`8a0b588`](https://github.com/georg157/TopologyOptimizationHelper.jl/tree/8a0b58817b0f53a0f281217ae9c898c3a75260c7).
The redesigned optimizer is on the `main` branch.

## Bugs fixed since publication

| bug | effect | fix |
|---|---|---|
| 2D PML used σ₀ = −log R/(4dpml/3) instead of 4dpml³/3 | 2D absorber 4× too weak at dpml = 0.5 | same profile as 1D |
| 2D optimizers over ρ (ε = cρ + 1) returned gradients in ε | objective and constraint gradients 11× too small; wrong direction with loss | gradients in ρ (∂ε/∂ρ = c) |
| ∂LDOS/∂ω used v'Ew = conj(vᵀ conj(E) v) | wrong for lossy ε; returned a 1-vector | uses conj(E); scalar |
| density filter tiled the design periodically | material at one edge leaked to the opposite edge | edge padding (Meep's non-periodic convention) |
| operators rebuilt for reporting dropped dpml/Rpml | ω₀, Q of a different PML when not using defaults | caller's arguments passed through |

Every gradient is now checked against finite differences (`test/`). CI runs the tests, lint, formatting
and type checks, and runs the unmodified published code with the Julia version and
packages it was published with.

## Repository map

```
.             README.md · CLAUDE.md
├── src/      the package (physics, design, solve, optimize, references) → src/README.md
├── test/     tests: finite-difference gradients, operators, filter     → test/README.md
├── paper/    notebooks, run scripts, data and figures of the paper      → paper/README.md
└── .github/  CI                                                          → .github/README.md
    └── workflows/                                                        → .github/workflows/README.md
```

```bash
make install       # dependencies of the checks below
make test          # the test suite
make check-full    # folder rules, lint (Aqua), formatting (JuliaFormatter) and types (JET)
make fmt           # format the code
make published     # run the code exactly as published (commit 8a0b588); needs Julia 1.11 and matplotlib
```
