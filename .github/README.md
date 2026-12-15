# `.github/` — GitHub configuration

↑ [Repository root](../README.md) · ↓ [`workflows/`](workflows/README.md)

* [`dependabot.yml`](dependabot.yml): weekly updates of the GitHub Actions used in CI.
* [`hooks/pre-commit`](hooks/pre-commit): local pre-commit checks (paper-v1 copies untouched, formatting,
  architecture). Enable once per clone: `git config core.hooksPath .github/hooks`.
* [`workflows/`](workflows/README.md): CI, lint/typecheck/format, CompatHelper, TagBot.
