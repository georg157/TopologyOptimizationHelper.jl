# Uriel in Python

↑ [Repository root](../README.md)

`uriel` calls the Julia package from Python through [juliacall](https://juliapy.github.io/PythonCall.jl/stable/juliacall/). It
has the same functions under the same names and gives the same results. Inputs and outputs are NumPy arrays.

## Install

```
pip install "uriel @ git+https://github.com/georg157/Uriel.jl#subdirectory=python"
```

The first `import uriel` installs the Julia packages, and Julia itself if it is missing. That takes several minutes and, on
x86-64 Linux and Windows, about 540 MB for the Pardiso solver. Later imports take about 4 seconds.

## Example

A binary cavity in 2D ([`examples/cavity_2d.py`](examples/cavity_2d.py)):

```python
import numpy as np
import uriel

omega = 2 * np.pi
grid = uriel.Grid((4, 4), resolution=20)
source = uriel.point_source(grid, (2, 0.3))
design = uriel.DesignRegion(
    grid,
    uriel.box_mask(grid, (3, 3)),
    eps_max=6 + 1e-4j,
    filter_radius=0.1,
    projection=uriel.TanhProjection(8),
    symmetry="mirror_x",
)
problem = uriel.CavityProblem(grid, design, source, omega)

p0 = np.random.default_rng(1).uniform(0.4, 0.6, len(design))
result = uriel.optimize_binary(problem, p0, maxeval=300)
print(result)       # LDOS 67 times that of vacuum, Q = 1.1e4
result.eps          # the structure, an array of grid.shape
```

The [manual](https://georg157.github.io/Uriel.jl/) describes the equations, the algorithms and every function.
`help(uriel.DesignRegion)` lists the arguments in Python.

## Differences from Julia

| Julia | Python |
|---|---|
| `ε_max`, `ω_pml`, `ρ_solid`, `κ_solid`, `ν` | `eps_max`, `omega_pml`, `rho_solid`, `kappa_solid`, `nu` |
| `result.ε`, `result.resonance.ω`, `result.history.ω₀` | `result.eps`, `result.resonance.omega`, `result.history["omega"]` |
| `symmetry = (:mirror_x, :mirror_y)` | `symmetry=("mirror_x", "mirror_y")` |
| `set_linear_solver!(:pardiso)` | `set_linear_solver("pardiso")` |
| `dipole_source(physics, point, 3)` | `dipole_source(physics, point, "z")` |
| `Elasticity2D(...; modulus = (f, f′))` | `Elasticity2D(..., modulus=(soft, stiff))`, interpolated linearly |

Fields on the grid are indexed `[ix, iy, iz]`. A source is a vector; for scalar waves
`source.reshape(grid.shape, order="F")` puts it on the grid.

## Limitations

- `import uriel` starts Julia inside the Python process, and the first use of each function is slower: about 10 s in all up to the
  end of a first small 2D optimization (`AcousticHelmholtz` and `Elasticity2D`: longer). After that, calls take as long as in Julia.
- Internal functions, such as gradients and other projections, have no Python version. `uriel.jl` is Julia's `Main` module:
  after `from uriel import jl`, `jl.seval("...")` runs any Julia code.
- Tested on Linux only.
