# LDOS of a dipole at the center of a disc with smooth edges (radius 0.5, height 0.5, ε up to 12), in cylindrical coordinates, relative to vacuum.
#     micromamba run -n mp python benchmark/meep_disc.py 1 80      # azimuthal order, resolution
import sys
import meep as mp
import numpy as np

mp.verbosity(0)
m, res = int(sys.argv[1]), int(sys.argv[2])
f = np.linspace(0.85, 1.15, 13)


def ldos(disc):
    material = {"epsilon_func": lambda q: 1 + 11 * np.exp(-((q.x / 0.5) ** 6) - (q.z / 0.25) ** 4)} if disc else {}
    sim = mp.Simulation(
        cell_size=mp.Vector3(2.5, 0, 4.4),
        dimensions=mp.CYLINDRICAL,
        m=m,
        resolution=res,
        boundary_layers=[mp.PML(1.0)],  # one of 0.5 changes the LDOS by up to 5%
        sources=[mp.Source(mp.GaussianSource(1.0, fwidth=0.4), mp.Er if m else mp.Ez, mp.Vector3())],
        force_complex_fields=m != 0,
        eps_averaging=False,
        **material,
    )
    spectrum = mp.Ldos(f)
    sim.run(mp.dft_ldos(ldos=spectrum), until_after_sources=150 if disc else 30)
    return np.array(sim.ldos_data)


print(*(f"{x:.3f}: {y:.3f}" for x, y in zip(f, ldos(True) / ldos(False))), sep="\n")
