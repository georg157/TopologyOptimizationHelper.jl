# CLAUDE.md — test/

↑ [root CLAUDE.md](../CLAUDE.md) · ↓ [typecheck/](typecheck/CLAUDE.md) · human docs: [README.md](README.md)

What is checked and how. Read this before adding or changing a test.

## Context
- `runtests.jl` includes every file into one module and brings in the internal names the tests use, by
  layer. Add a name there when a test needs it.
- `check_gradient` (`fd_utils.jl`) compares an analytic gradient with central differences along random
  directions. It is the most important check in the repository.
- `TOH` is the package. Reach a private function through its layer, e.g. `TOH.Solve._factor`.
- `test_solvers.jl` selects Pardiso, which changes the global solver; it sets it back.

## Rules
- New differentiable code ⇒ new `check_gradient` test. Use complex directions for complex
  parameters, and test both 1D and 2D when geometry is involved.
- Keep problems tiny (resolution 10–20) so the suite stays fast. Use `MersenneTwister` seeds.
- Optimizer tests assert *outcomes* (constraint satisfied, objective improved by a margin)
  with budgets that were measured to converge. If you change defaults, re-measure before
  loosening thresholds.
- `legacy_reference.jl` is verbatim published code: do not edit or reformat it.
- `architecture.jl` uses only Base so it runs without the package
  environment. A new documented directory goes in its `DOC_DIRS`.
- Gradient FD checks must test a pure function of its input: create a fresh
  `PoleObjective` (or call it at the same points) so no cached state leaks in.
- Each file must run on its own: define ω and the problems it uses, never rely on an earlier file.
- Never weaken, skip or delete a test to make it pass. If a tolerance is wrong, measure the right one and
  say how in a comment.
