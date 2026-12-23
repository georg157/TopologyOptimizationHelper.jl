# `docs/` — the website

↑ [Repository root](../README.md)

`julia cli.jl docs` builds the site into `docs/build/`; open `docs/build/index.html`. A push to `main`
publishes it through GitHub Pages.

| file | page |
|---|---|
| [`make.jl`](make.jl) | builds everything; the page order is set here |
| [`src/index.md`](src/index.md) | home |
| [`src/tutorial.md`](src/tutorial.md) | get started: a first cavity, step by step. Its code runs at every build |
| [`src/howto.md`](src/howto.md) | short recipes for common tasks. Their code runs too |
| [`src/method.md`](src/method.md) | why the method works |
| [`src/reference.md`](src/reference.md), [`src/internals.md`](src/internals.md) | every function, from the docstrings |
| [`src/about.md`](src/about.md) | the papers and the author |

"What did not work" is copied from [`src/optimize/README.md`](../src/optimize/README.md) at build time, so
there is one place to edit it.
