# CLAUDE.md — test/

↑ [root CLAUDE.md](../CLAUDE.md) · human docs: [README.md](README.md)

- A bug fix adds a test here that fails on `paper-v1` behaviour.
- Keep problems tiny (resolution ≤ 20). The optimizers `@show` every step: wrap them in
  `redirect_stdout(f, devnull)`.
- `architecture.jl` uses only Base, so it runs without the package environment.
