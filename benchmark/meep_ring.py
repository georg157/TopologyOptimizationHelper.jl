# The ring resonator of Meep's tutorial (n = 3.4, inner radius 1, width 1), E_z polarization:
# frequency and Q of three modes. Reference values for test/test_meep.jl.
#     micromamba create -n mp -c conda-forge pymeep && micromamba run -n mp python benchmark/meep_ring.py 40
import sys
import meep as mp

mp.verbosity(0)
res = int(sys.argv[1]) if len(sys.argv) > 1 else 20
n, w, r, pad, dpml = 3.4, 1, 1, 4, 2
size = 2 * (r + w + pad + dpml)
probe = mp.Vector3(r + 0.1)
for f in (0.118, 0.147, 0.175):
    sim = mp.Simulation(
        cell_size=mp.Vector3(size, size),
        resolution=res,
        boundary_layers=[mp.PML(dpml)],
        geometry=[mp.Cylinder(radius=r + w, material=mp.Medium(index=n)), mp.Cylinder(radius=r)],
        sources=[mp.Source(mp.GaussianSource(f, fwidth=0.03), mp.Ez, probe)],
        symmetries=[mp.Mirror(mp.Y)],
    )
    modes = mp.Harminv(mp.Ez, probe, f, 0.03)
    sim.run(mp.after_sources(modes), until_after_sources=500)
    for m in modes.modes:
        print(f"meep {mp.__version__} resolution {res}: f = {m.freq:.6f}, Q = {m.Q:.1f}")
