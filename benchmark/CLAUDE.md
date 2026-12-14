# CLAUDE.md — benchmark/

↑ [root CLAUDE.md](../CLAUDE.md) · human docs: [README.md](README.md)

- `legacy.jl` is generated from `git show paper-v1:src/*.jl`. Never edit or format it
  (it is in `.JuliaFormatter.toml`'s ignore list).
- After performance work, re-run `per_evaluation.jl` and update the table in README.md.
- Report timings with the problem size, resolution, thread count and Julia version.
  Use medians of several runs.
