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
4. **Objectives must be pure functions of `p`** while an optimizer (sub)problem runs. Mode
   references change only through `set_reference!`, never inside `evaluate!`. Violating
   this stalls CCSA/MMA (measured; see git history of `src/optimize.jl`).
5. `benchmark/legacy.jl` and `test/legacy_reference.jl` are verbatim paper-v1 copies. Never
   edit or format them.
6. Plotting stays out of the core dependencies.

## Architecture rules (checked by `test/architecture.jl`, in tests, pre-commit and CI)
1. **`src/` is a strict stack** in include order: grid → physics → design → solve → optimize →
   bounds → references. A file uses only names defined in itself or earlier files. No upward
   references, hence no cycles. Adding methods to an earlier function in a later file is fine.
   A new file goes where its dependencies are all above it.
2. **Layer roles:** grid (geometry, no physics) · physics (operators K, M, sources) · design
   (p → ε maps) · solve (LDOS, resonances, adjoints) · optimize (objectives, constraints,
   pipeline) · bounds (dual bounds, reads solve) · references (analytic reference structures, top only).
3. **Docs tree:** every documented directory has a README.md (humans) and CLAUDE.md (agents).
   Each CLAUDE.md links ↑ to its parent's only, and the parent links ↓ to it. All relative links
   resolve.
4. Core code never depends on `examples/`, `benchmark/` or `paper/`, and never on plotting.

## Style
Explicit adjoints over AD for anything in the inner loop. Docstrings on all exports.
Physics conventions: e^{-iωt}, c = 1, ω = 2π/λ, Im ω₀ < 0 for leaky modes.
