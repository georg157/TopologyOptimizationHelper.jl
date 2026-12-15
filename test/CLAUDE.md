# CLAUDE.md — test/

↑ [root CLAUDE.md](../CLAUDE.md) · ↓ [typecheck/](typecheck/CLAUDE.md) · human docs: [README.md](README.md)

- New differentiable code ⇒ new `check_gradient` test. Use complex directions for complex
  parameters, and test both 1D and 2D when geometry is involved.
- Keep problems tiny (resolution 10–20) so the suite stays fast. Use `MersenneTwister` seeds.
- Optimizer tests assert *outcomes* (constraint satisfied, objective improved by a margin)
  with budgets that were measured to converge. If you change defaults, re-measure before
  loosening thresholds.
- `legacy_reference.jl` is verbatim paper-v1 code: do not edit or reformat it.
- `architecture.jl` uses only Base so the pre-commit hook and CI run it without the package
  environment. A new documented directory goes in its `DOC_DIRS`.
- Gradient FD checks of mode-dependent quantities must fix the mode reference
  (`set_reference!`) so the function under test is a pure function of its input.
