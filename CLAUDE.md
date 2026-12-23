# CLAUDE.md — repository root (paper code)

Guidance for coding agents. Human-facing overview: [README.md](README.md).
Child guides: [src/](src/CLAUDE.md) · [test/](test/CLAUDE.md) · [paper/](paper/CLAUDE.md) ·
[.github/](.github/CLAUDE.md)

## What this is
The code of Optics Express 34(5), 7629. This is release `paper-v1`. The code exactly as
published is commit `8a0b588`. The release changes **structure, tests and bug fixes only**: no algorithm
changes, no new features, no performance work. Improvements go to `main`.

## Rules
- A bug fix comes with a test that fails before it and passes after, and its row in the
  README's bug table.
- `make test` and `make check-full` must pass. `make fmt` formats everything except `paper/`.
- Every gradient has a finite-difference test (`test/test_solve.jl`).
- Keep function names and signatures: the notebooks in `paper/` call them. New keywords must
  default to the old behaviour.
- `src/` files form a dependency graph with no cycles; every documented directory has a
  README.md and a CLAUDE.md linked ↑/↓ (`julia test/architecture.jl`).
- Plotting stays out of the package dependencies (notebooks bring their own).
- Physics conventions: e^{-iωt}, c = 1, ω = 2π/λ, Im ω₀ < 0 for leaky modes.
