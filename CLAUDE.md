# CLAUDE.md — repository root

Guidance for coding agents. Human-facing overview: [README.md](README.md).
Child guides: [src/](src/CLAUDE.md) · [test/](test/CLAUDE.md) · [examples/](examples/CLAUDE.md) ·
[docs/](docs/CLAUDE.md) · [benchmark/](benchmark/CLAUDE.md) · [proofs/](proofs/CLAUDE.md) ·
[python/](python/CLAUDE.md)

Read this file, then the guide of the folder you will change. Each guide gives the context, the rules with
their reasons, and the tests that guard that code.

## What this is
A Julia package for topology optimization of resonant cavities (maximize the LDOS of a
resonance at a target frequency). It is the code behind Optics Express 34(5), 7629 (preprint arXiv:2511.16643) and
arXiv:2610.42003 (Gearbox cavities); see `CITATION.bib`. Tag `paper-v1` is the paper's algorithm with
structure, tests and bug fixes added: never move or delete it. The code exactly as published is commit `8a0b588`. `main`
replaces it with the pole-matched objective (`optimize_gray`, `optimize_binary`).

## Commands
- `make` lists everything. `make install` once per clone: dependencies and the pre-commit hook.
- `make test`: all tests and lint. All files are included from `test/runtests.jl`; helpers
  live in `test/fd_utils.jl`.
- `make check`: what the pre-commit hook checks (format of staged files, architecture rules, frozen paper code).
- `make check-full`: `check` plus `make lint` (Aqua), `make fmt-check` and `make type` (JET). CI fails on any of them.
- `make test-python`: the Python interface. `make fmt` formats; `make proofs`; `make example NAME=cavity_2d`; `make bench NAME=pipeline ARGS="..."`.
- Architecture check alone, with no packages needed: `julia test/architecture.jl`.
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
   Violating this stalled CCSA/MMA and breaks line searches (measured; see commit `946f48a`).
5. `benchmark/legacy.jl` and `test/legacy_reference.jl` are verbatim copies of the published code (`8a0b588`). Never
   edit or format them.
6. Plotting stays out of the core dependencies.

## Architecture rules (checked by `test/architecture.jl`, in tests, pre-commit and CI)
1. **One folder per layer in `src/`, no cycles:** grid (the simulation box) → waves (the operators K
   and M of each wave type) → design (p → ε, with ssp) → solve (LDOS, resonances, adjoints, smaller
   equivalent systems) → optimize (problem, objective, search) → bounds. Each folder is a module that
   can only use the ones before it, so Julia enforces the order between folders.
2. **Files inside a folder have no cycles either:** file f depends on g when f uses a name first
   defined in g (adding methods to g's function counts). Types used in signatures or fields must be
   included before their use.
3. **Docs:** every folder of code has a README.md (humans who know Maxwell's equations: what problem it solves, how, an
   example that runs, limitations) and a CLAUDE.md (agents: context, rules with reasons, tests, common changes). Each
   CLAUDE.md links ↑ to its parent's only, and the parent links ↓ to it. All relative links resolve.
   `.github/` has neither: GitHub would show a README there on the front page instead of the root one.
4. Core code never depends on `examples/` or `benchmark/`, and never on plotting.

## Experimentation philosophy
Build up by dimension: 1D → 2D → 3D. Settle each one before moving up, then carry every
speed-up, simplification or fix found at a higher dimension back down to the lower ones and
re-measure there (e.g. the active-set retraction, found in 2D, gave 5× in 1D). Compare at
equal factorizations and equal wall time, over several seeds. Keep what wins, drop what doesn't.

## Style
Explicit adjoints over AD for anything in the inner loop. Docstrings on all exports.
Physics conventions: e^{-iωt}, c = 1, ω = 2π/λ, Im ω₀ < 0 for leaky modes.

## Continuous integration (`.github/`)
- `workflows/CI.yml`: one file, four jobs, on pushes to `main` and on pull requests: the tests on Julia 1.10 and the current
  release (Linux); `make check-full` and the Lean proofs; the Python interface; the website. They call the `Makefile`, so
  running the same command locally tells you what CI will say.
- `hooks/pre-commit` runs the quick checks (format, architecture, frozen paper code) at each commit. `make install`
  turns it on, and `make check` runs it by hand. A quick check belongs in the hook, a slow one in `check-full`.
- Keep the Julia versions aligned with `[compat] julia` in `Project.toml`. No secrets in the file.
- Never skip or `continue-on-error` a failing check to get green.

## Git
- `main` is the released line. Never move or delete tag `paper-v1`, and never rewrite published history.
- One logical change per commit. The subject says in plain words what a user gets, with no prefix.
