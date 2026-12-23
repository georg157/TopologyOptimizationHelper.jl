# CLAUDE.md — docs/

↑ [root CLAUDE.md](../CLAUDE.md) · human docs: [README.md](README.md)

The website, built with Documenter.jl. The READMEs explain the code; the site teaches someone to use the
package.

## Rules
- Each page has one job: tutorial (learn by doing), how-to (one task), method (why), reference (what,
  exactly). Do not mix them; link instead.
- Put code in `@example` blocks so that it runs at every build. Keep the whole build under a few minutes:
  small grids, small budgets.
- A new exported name must appear in `src/reference.md`; the build fails if it does not.
- Write for a smart reader who has not seen the code. Explain a term the first time it appears.
- `src/notes.md` is generated: edit `src/optimize/README.md`.
- State results only with the setup they were measured on.
