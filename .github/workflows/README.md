# `.github/workflows/` — continuous integration

↑ [`.github/`](../README.md) · ↑↑ [Repository root](../../README.md)

| workflow | runs | purpose |
|---|---|---|
| [`CI.yml`](CI.yml) | push to main/george-paper, PRs | `Pkg.test()` (tests + Aqua lint) on Julia 1.10 (LTS), 1 (latest) and pre |
| [`Quality.yml`](Quality.yml) | push, PRs | JuliaFormatter check, architecture rules (`test/architecture.jl`), JET static type analysis on 1.10 and 1, and the Lean proofs in `proofs/` |
| [`CompatHelper.yml`](CompatHelper.yml) | daily | PRs to bump `[compat]` bounds |
| [`TagBot.yml`](TagBot.yml) | on registration | creates GitHub releases for registered versions |
