# `benchmark/` — performance measurements and the legacy implementation

↑ [Repository root](../README.md)

| file | contents |
|---|---|
| [`legacy.jl`](legacy.jl) | verbatim copy of `src/` at tag `paper-v1` (module `Legacy`, PyPlot removed), so old and new can run side by side |

Per-evaluation timings of paper-v1 vs. this version are produced by
[`paper/compare_legacy.jl`](../paper/README.md). A dedicated benchmark suite arrives with
the Phase 1 performance work.
