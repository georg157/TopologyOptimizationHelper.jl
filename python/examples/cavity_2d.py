"""A binary 2D cavity (E_z polarization), the Python version of examples/cavity_2d.jl.

    python python/examples/cavity_2d.py
"""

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
print(result)
print("permittivity:", result.eps.shape, "from", result.eps.real.min(), "to", result.eps.real.max())
