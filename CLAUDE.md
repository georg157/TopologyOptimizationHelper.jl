# CLAUDE.md — repository root

Guidance for coding agents. Human-facing overview: [README.md](README.md).
Child guides: [src/](src/CLAUDE.md) · [test/](test/CLAUDE.md) · [examples/](examples/CLAUDE.md) ·
[paper/](paper/CLAUDE.md) · [benchmark/](benchmark/CLAUDE.md) · [.github/](.github/CLAUDE.md)

## What this is
A Julia package for topology optimization of resonant cavities (LDOS / Q maximization with a
resonance-frequency constraint). It backs Optics Express 34(5), 7629 (preprint arXiv:2511.16643) and arXiv:2610.42003 (Gearbox cavities)
(see `CITATION.bib`). Tag `paper-v1` is the frozen paper code: never move or delete it.

## Commands
- Tests (includes Aqua lint): `julia --project -e 'using Pkg; Pkg.test()'`
- Single test file: `julia --project=<env with Test,Random> test/runtests.jl` (all files are
  included from runtests.jl; helpers live in `test/fd_utils.jl`).
- Typecheck: `julia --project=test/typecheck test/typecheck/jet.jl` (after `Pkg.develop(path=".")`).
- Format: `julia -e 'using JuliaFormatter; format(".")'`. CI fails on unformatted code.
- Minimum Julia: 1.10 (LTS).

## Invariants: do not break these
1. **Every gradient has a finite-difference test.** Adding an objective, projection or
   physics without a `check_gradient` test in `test/test_gradients.jl` is incomplete.
2. **Gradient convention:** for a real f of complex ε, functions return complex `g` with
   `δf = Re(Σ g .* δε)`. Holomorphic quantities (ω₀, bᵀA⁻¹b) return their complex derivative.
3. **K and M are complex symmetric** (transpose, not adjoint). The single-adjoint-solve
   formulas rely on it. Test it for every new physics.
4. **Objectives must be pure functions of `p`** while an optimizer (sub)problem runs. Mode
   references change only through `set_reference!`, never inside `evaluate!`. Violating
   this stalls CCSA/MMA (measured; see git history of `src/optimize.jl`).
5. `benchmark/legacy.jl` and `test/legacy_reference.jl` are verbatim paper-v1 copies. Never
   edit or format them.
6. Plotting stays out of the core dependencies.

## Style
Explicit adjoints over AD for anything in the inner loop. Docstrings on all exports.
Physics conventions: e^{-iωt}, c = 1, ω = 2π/λ, Im ω₀ < 0 for leaky modes.
