# `test/` — test suite

↑ [Repository root](../README.md)

Run with `make test`.

| file | checks |
|---|---|
| [`runtests.jl`](runtests.jl) | entry point; `check_gradient` (central finite differences along random directions) |
| [`test_physics.jl`](test_physics.jl) | operators complex symmetric; the 2D PML along x equals the 1D one |
| [`test_solve.jl`](test_solve.jl) | every gradient by finite differences (LDOS in ε and in ρ, ∂/∂ω, ω₀, LDOS at Re ω₀), lossless and lossy; PML arguments reach every operator |
| [`test_design.jl`](test_design.jl) | filter: partition of unity, no wrap-around, centred response; threshold |
| [`test_optimize.jl`](test_optimize.jl) | 1D optimizers run and improve the LDOS |
| [`architecture.jl`](architecture.jl) / [`test_architecture.jl`](test_architecture.jl) | `src/` dependencies acyclic, docs tree, no plotting dependency |
| [`test_quality.jl`](test_quality.jl), [`lint/`](lint/Project.toml) | Aqua lint and the formatter: `make lint`, `make fmt` |
| [`typecheck/`](typecheck/jet.jl) | static type analysis with JET: `make type` |
| [`published.jl`](published.jl) | the code as published (commit `8a0b588`) loads and its 1D optimizers improve the LDOS: `make published` |
