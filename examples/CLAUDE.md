# CLAUDE.md — examples/

↑ [root CLAUDE.md](../CLAUDE.md) · human docs: [README.md](README.md)

Short scripts, one per kind of cavity. They are the first code a new user reads.

## Context
- Run one with `julia cli.jl example cavity_2d`.
- `fabry_perot.jl` is a helper, not an example: the quarter-wave Fabry–Pérot cavity, used by `cavity_1d.jl` and by the
  tests as a structure with a known answer.

## Rules
- Examples must run unmodified against the current API. Smoke-run them with tiny budgets
  (`MAXEVAL=20 RESOLUTION=10`) after API changes.
- Read budgets/resolutions from `ENV` with sensible defaults. No plotting dependencies.
- Keep them short and commented. They are documentation.
