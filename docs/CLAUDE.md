# CLAUDE.md — docs/

↑ [root CLAUDE.md](../CLAUDE.md) · human docs: [README.md](README.md)

The website, built with Documenter.jl. The READMEs explain the code; the site is the manual of the package.

## Rules
- Structure as in the Meep and NLopt manuals. Each page has one job: Home (definition, features, citing), Introduction (the
  equations, units, scope), Algorithms (one entry per method), Tutorials (running code), Reference (docstrings), Citing. Link between
  pages instead of repeating.
- Write for a reader who knows Maxwell's equations. Do not explain what a cavity or a resonance is; define
  every symbol and every term specific to this package.
- An entry in `src/algorithms.md` says what the method computes, its cost, what it assumes, how it fails, and whom to cite. A new
  method needs an entry.
- Check a reference against the publisher or arXiv before adding it.
- One symbol, one meaning, on every page and in every exported docstring. The table is under [Notation](#notation) below and stays off the site; for example
  `A⁻¹b` is always `v` and `Γ` is always a half-width. American spelling.
- Put tutorial code in `@example` blocks so that it runs at every build. Keep the whole build under a few minutes:
  small grids, small budgets.
- A new exported name needs a heading and a `@docs` block on a page in `src/reference/` (the build fails without it) and a row in
  `src/reference.md`.
- A docstring of an exported name is a page of the manual: what it does in a sentence or two, then a list of its arguments. Put
  implementation details and measurements in a comment above the docstring.
- Leave variants that were tried and dropped off the site. They belong in `src/optimize/README.md`.
- State results only with the setup they were measured on.

## Notation

Each page still defines a symbol where it first uses it.

| symbol | meaning |
|:---|:---|
| `ω`, `ω₀` | target frequency; complex frequency of a resonance |
| `ω̂₀` | estimate of `ω₀` from the pole-matched objective |
| `Γ`, `Q` | half-width `−Im ω₀` of a resonance; quality factor `Re ω₀ / 2Γ` |
| `W` | half-width of the frequency window over which the LDOS is averaged |
| `K`, `M`, `A(ω)` | stiffness and mass matrices; `K − ω²M` |
| `b`, `v`, `u` | source; driven field `A⁻¹b`; field of a mode |
| `p`, `ρ̃`, `ρ̂`, `ε` | design variables; filtered density; projected density; material |
| `β`, `η` | steepness and threshold of the projection |
