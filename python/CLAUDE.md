# CLAUDE.md — python/

↑ [root CLAUDE.md](../CLAUDE.md) · human docs: [README.md](README.md)

A thin Python interface: `uriel/__init__.py` converts arguments, calls the Julia function of the same name, and converts the
result. There is no numerical code here.

## Rules
- Same names and defaults as Julia, with Greek letters spelled out. Validate in Julia, not here; the exception is what only
  Python can get wrong (array shape, axis names).
- NumPy is row-major and Julia column-major. Pass every array through `_vector`, `_mask` or `_array`, which keep the index
  order `[ix, iy, iz]`. An array handed over any other way can silently swap axes.
- Return copies, never views of Julia memory.
- A new exported Julia name needs a counterpart: `test_every_exported_name_has_a_counterpart` fails until it has one.
- `uriel/juliapkg.json` names the commit of Uriel.jl that users get. Move it to the release tag at each release, together with
  `version` in `pyproject.toml`. The tests ignore it and use this copy of the package.
- juliacall and Julia's PythonCall must have the same version; the `Makefile` takes care of it.

## Tests
`make test-python` compares each function with the same problem in plain Julia, on grids with different lengths per axis and
off-center sources, so that a swapped axis shows.
