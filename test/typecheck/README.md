# `test/typecheck/` — static type analysis (JET)

↑ [`test/`](../README.md) · ↑↑ [Repository root](../../README.md)

[JET.jl](https://github.com/aviatesk/JET.jl) analyzes the package without running it and
reports calls that would fail (no matching method, undefined names, type instabilities that
lead to errors). It is kept in its own environment because each JET release supports only
particular Julia versions.

```bash
julia --project=test/typecheck -e 'using Pkg; Pkg.develop(path="."); Pkg.instantiate()'
julia --project=test/typecheck test/typecheck/jet.jl
```

CI runs this in [`.github/workflows/Quality.yml`](../../.github/workflows/README.md).
