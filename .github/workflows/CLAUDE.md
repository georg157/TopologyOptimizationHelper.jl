# CLAUDE.md — .github/workflows/

↑ [.github/CLAUDE.md](../CLAUDE.md) · human docs: [README.md](README.md)

- Keep the Julia matrix in `CI.yml` aligned with `[compat] julia` in `Project.toml`.
- JET is version-sensitive: run it only on versions its compat supports (`test/typecheck/Project.toml`).
- Never skip or `continue-on-error` a failing test or lint job to get green.
