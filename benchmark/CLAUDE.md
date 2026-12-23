# CLAUDE.md — benchmark/

↑ [root CLAUDE.md](../CLAUDE.md) · human docs: [README.md](README.md)

Measured results. Read this before running or quoting a timing.

## Context
- `legacy.jl` is the paper code, kept to compare old and new side by side.
- `pipeline.jl` runs one optimization per call and prints one line; `suite.jl` runs every method;
  `meep_ring.py` needs Meep from conda-forge.

## Rules
- `legacy.jl` is generated from `git show paper-v1:src/*.jl`. Never edit or format it
  (it is in `.JuliaFormatter.toml`'s ignore list).
- After performance work, re-run `per_evaluation.jl` and update the table in README.md.
- Report timings with the problem size, resolution, thread count and Julia version.
  Use medians of several runs.
- Compare optimizers at equal factorizations *and* report time; compare over several seeds.
- Run one timing at a time. Pardiso takes every core whatever `-t` says, so parallel runs need
  `set_linear_solver!(:pardiso; threads = 1)` and `MKL_NUM_THREADS=1`.
