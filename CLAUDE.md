# CLAUDE.md — repository root

Guidance for coding agents. Human-facing overview: [README.md](README.md).
Child guides: [src/](src/CLAUDE.md) · [test/](test/CLAUDE.md) · [examples/](examples/CLAUDE.md) ·
[paper/](paper/CLAUDE.md) · [benchmark/](benchmark/CLAUDE.md) · [ext/](ext/CLAUDE.md) ·
[proofs/](proofs/CLAUDE.md) · [.github/](.github/CLAUDE.md)

## What this is
A Julia package for topology optimization of resonant cavities (maximize the LDOS of a
resonance at a target frequency). It backs Optics Express 34(5), 7629 (preprint arXiv:2511.16643) and arXiv:2610.42003 (Gearbox cavities)
(see `CITATION.bib`). Tag `paper-v1` is the frozen paper code: never move or delete it.
Branch `george-paper` keeps the paper's algorithm (architectural changes and bug fixes only); `main`
replaces it with the pole-matched objective (`optimize_grey`, `optimize_binary`).

## Commands
- Tests (includes Aqua lint): `julia --project -e 'using Pkg; Pkg.test()'`
- Single test file: `julia --project=<env with Test,Random> test/runtests.jl` (all files are
  included from runtests.jl; helpers live in `test/fd_utils.jl`).
- Typecheck: `julia --project=test/typecheck test/typecheck/jet.jl` (after `Pkg.develop(path=".")`).
- Format: `julia -e 'using JuliaFormatter; format(".")'`. CI fails on unformatted code.
- Architecture check: `julia test/architecture.jl` (no package environment needed).
- Pre-commit hook (once per clone): `git config core.hooksPath .github/hooks`.
- Minimum Julia: 1.10 (LTS).

## Invariants: do not break these
1. **Every gradient has a finite-difference test.** Adding an objective, projection or
   physics without a `check_gradient` test in `test/test_gradients.jl` is incomplete.
2. **Gradient convention:** for a real f of complex ε, functions return complex `g` with
   `δf = Re(Σ g .* δε)`. Holomorphic quantities (ω₀, bᵀA⁻¹b) return their complex derivative.
3. **K and M are complex symmetric** (transpose, not adjoint). The single-adjoint-solve
   formulas rely on it. Test it for every new physics.
4. **Objectives must be pure functions of `p`** while an optimizer stage runs. Cached state
   (factorizations, the retraction's last solve) may only save work, never change a value.
   Violating this stalled CCSA/MMA and breaks line searches (measured; see branch `george-paper`).
5. `benchmark/legacy.jl` and `test/legacy_reference.jl` are verbatim paper-v1 copies. Never
   edit or format them.
6. Plotting stays out of the core dependencies.

## Architecture rules (checked by `test/architecture.jl`, in tests, pre-commit and CI)
1. **`src/` files form a dependency graph with no cycles.** File f depends on g when f uses a
   name first defined in g (adding methods to g's function counts). Any direction is fine; a
   cycle is not. Types used in signatures or fields must still be included before their use.
2. **File roles:** grid (geometry, no physics) · physics (operators K, M, sources) · design
   (p → ε maps) · solve (LDOS, source pole, resonances, adjoints, linear solvers) · condense
   (eliminate the fixed exterior once) · evaluator
   (`CavityProblem`, objectives, retraction) · algorithms (`lbfgs_box`) · pipeline
   (`optimize_grey`, `optimize_binary`, stages) · bounds (dual bounds) · references (analytic
   reference structures).
3. **Docs tree:** every documented directory has a README.md (humans) and CLAUDE.md (agents).
   Each CLAUDE.md links ↑ to its parent's only, and the parent links ↓ to it. All relative links
   resolve.
4. Core code never depends on `examples/`, `benchmark/` or `paper/`, and never on plotting.

## Experimentation philosophy
Build up by dimension: 1D → 2D → 3D. Get each one excellent before moving up, then carry every
speed-up, simplification or fix found at a higher dimension back down to the lower ones and
re-measure there (e.g. the active-set retraction, found in 2D, gave 5× in 1D). Compare at
equal factorizations and equal wall time, over several seeds. Keep what wins, drop what doesn't.

## Style
Explicit adjoints over AD for anything in the inner loop. Docstrings on all exports.
Physics conventions: e^{-iωt}, c = 1, ω = 2π/λ, Im ω₀ < 0 for leaky modes.
