# `docs/`: the website

↑ [Repository root](../README.md)

`julia cli.jl docs` builds the site with Documenter.jl into `docs/build/`; open `docs/build/index.html`. A push to `main`
publishes it through GitHub Pages. The structure follows the manuals of Meep and NLopt.

| file | page |
|---|---|
| [`make.jl`](make.jl) | builds the site and sets the page order |
| [`src/index.md`](src/index.md) | Home: definition, features, installation, citing |
| [`src/introduction.md`](src/introduction.md) | Introduction: equations, LDOS, discretization, units, scope |
| [`src/algorithms.md`](src/algorithms.md) | Algorithms: each method with its references, assumptions and failure modes |
| [`src/tutorials/cavity.md`](src/tutorials/cavity.md), [`src/tutorials/tasks.md`](src/tutorials/tasks.md) | Tutorials: a complete 2D example, and common tasks. Their code runs at every build |
| [`src/reference.md`](src/reference.md), [`src/internals.md`](src/internals.md) | Reference: exported and internal functions, from the docstrings |
| [`src/citing.md`](src/citing.md) | Citing: BibTeX entries, related work, license |

The page "What did not work" is copied from [`src/optimize/README.md`](../src/optimize/README.md) at build time. Edit it there.
