# CLAUDE.md — test/typecheck/

↑ [test/CLAUDE.md](../CLAUDE.md) · human docs: [README.md](README.md)

- Must report zero problems. If JET flags a captured-and-reassigned variable (`Core.Box`),
  rename the outer variable rather than suppressing the report.
- Bump the JET compat in `Project.toml` when CI's Julia versions move.
