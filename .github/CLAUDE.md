# CLAUDE.md — .github/

↑ [root CLAUDE.md](../CLAUDE.md) · ↓ [workflows/](workflows/CLAUDE.md) · human docs: [README.md](README.md)

- Do not add secrets or tokens to workflow files. TagBot and CompatHelper use the built-in
  `GITHUB_TOKEN`.
- `hooks/pre-commit` runs the same checks as `workflows/Quality.yml` (format, architecture) plus
  the paper-v1 guard. Keep them in step; heavy checks (tests, JET) stay in CI.
