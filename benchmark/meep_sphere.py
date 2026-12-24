# The mode l = 3, m = 0 of a sphere (ε = 12) against its exact frequency, with and without Meep's subpixel averaging.
#     micromamba run -n mp python benchmark/meep_sphere.py 16
import sys
import meep as mp

mp.verbosity(0)
res = int(sys.argv[1]) if len(sys.argv) > 1 else 16
x = (1.940641111278597 - 0.0065024895221258245j) / 6.283185307179586  # f a
for averaging in (False, True):
    df, dg = [], []
    for s in (0.98, 0.9933, 1.0067, 1.02):
        a = x.real * s
        f = x / a
        size = -(-(2 * a + 2) * res // 2) * 2 / res  # an even number of pixels
        sim = mp.Simulation(
            cell_size=mp.Vector3(size, size, size),
            resolution=res,
            boundary_layers=[mp.PML(0.5)],
            geometry=[mp.Sphere(a, material=mp.Medium(epsilon=12))],
            eps_averaging=averaging,
            sources=[mp.Source(mp.GaussianSource(f.real, fwidth=0.2), mp.Ez, mp.Vector3(0, 0, z)) for z in (0.7 * a, -0.7 * a)],
            symmetries=[mp.Mirror(mp.X), mp.Mirror(mp.Y), mp.Mirror(mp.Z, phase=-1)],
        )
        modes = mp.Harminv(mp.Ez, mp.Vector3(0.02, 0.03, 0.72 * a), f.real, 0.25)
        sim.run(mp.after_sources(modes), until_after_sources=100)
        m = max((m for m in modes.modes if m.Q > 45), key=lambda m: abs(m.amp))
        df.append(m.freq / f.real - 1)
        dg.append(m.decay / f.imag - 1)
    rms = lambda v: 100 * (sum(e * e for e in v) / len(v)) ** 0.5
    print(f"resolution {res}, averaging {averaging}: frequency error {rms(df):.2f}%, linewidth error {rms(dg):.1f}%")
