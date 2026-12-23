# `test/typecheck/`: static type analysis (JET)

↑ [`test/`](../README.md) · ↑↑ [Repository root](../../README.md)

[JET.jl](https://github.com/aviatesk/JET.jl) analyzes the package without running it and
reports calls that would fail (no matching method, undefined names, type instabilities that
lead to errors). It is kept in its own environment because each JET release supports only
particular Julia versions.

```bash
make type
```

CI runs it as part of `make check-full`.
