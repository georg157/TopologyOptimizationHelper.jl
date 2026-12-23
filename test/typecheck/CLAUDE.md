# CLAUDE.md — test/typecheck/

↑ [test/CLAUDE.md](../CLAUDE.md) · human docs: [README.md](README.md)

Static type analysis with JET, in its own environment.

## Context
- JET finds undefined names, wrong argument types and calls that cannot succeed, without running the code.
- It covers all layer modules (checked once by planting an error in `Solve`).
- Each JET release supports only certain Julia versions, hence the separate `Project.toml`.

## Rules
- Must report zero problems. If JET flags a captured-and-reassigned variable (`Core.Box`),
  rename the outer variable rather than suppressing the report.
- Bump the JET compat in `Project.toml` when CI's Julia versions move.
