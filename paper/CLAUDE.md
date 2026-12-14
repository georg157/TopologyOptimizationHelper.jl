# CLAUDE.md — paper/

↑ [root CLAUDE.md](../CLAUDE.md) · human docs: [README.md](README.md)

- Each figure script starts with `# Paper figure: <Fig. N> — …` and cites the article.
  Figure numbers are TODO until verified against the published PDF; never guess them.
- Scripts write data to `paper/results/` (git-ignored). No plotting dependencies here.
- `compare_legacy.jl` loads `benchmark/legacy.jl`; keep that file verbatim.
- If you change numerical defaults in `src/`, re-run `compare_legacy.jl` and update the
  table in README.md with the measured values.
