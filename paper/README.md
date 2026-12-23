# `paper/` — notebooks, run scripts and data of the paper

↑ [Repository root](../README.md)

Everything used to produce Optics Express 34(5), 7629, kept together so the notebooks find
their data by relative path: Jupyter notebooks (`*.ipynb`), run scripts (`*.jl`, e.g.
`final_test_outside.jl`, `concentric_rings.jl`, `pengning.jl`), their inputs and outputs
(`*_epsilon_init.txt`, `*_epsilon_opt.txt`, `*_LDOS_vals.txt`, `*_Qs.txt`, `*.npy`), the
figures (`figures_and_images/`) and the bibliography (`urop_refs.bib`).

Run them from this directory with an environment that has the package and the plotting
packages they use (PyPlot):

```bash
cd paper
julia --project=. -e 'using Pkg; Pkg.develop(path=".."); Pkg.add("PyPlot")'
```

They were run with the code as published (commit `8a0b588`); with the bug fixes made since, 2D results
differ (see the bug table in the root README).
