# Changelog

Versions follow [semantic versioning](https://semver.org): before 1.0, a new minor version can break scripts.

## 0.5.1

- `optimize_gray` and `optimize_binary` find much better designs for `Maxwell3D`, most of all on fine grids: the near field of the dipole, which
  grows as 1/h³ with the grid step h, no longer hides the resonance. A 3D cavity on a cylindrical grid (ε = 12, resolution 60, 600 solves, six
  starts) reaches 10 to 300 times the LDOS, checked at resolution 200. Reported LDOS and Q values were always right.
- `TEHelmholtz` (H_z) and `AcousticHelmholtz` set up on fine grids: memory and time grew with the square of the number of nodes. On a 1.6 λ square,
  resolution 40 takes 0.1 GB instead of 3.7 GB, and resolution 120, which ran out of memory, takes a second. Results are the same.
- Fixed: `ldos` read memory past the end of a permittivity array that was too short for a `ScalarHelmholtz` grid, and ignored the rest of one that was
  too long. Both are errors now.
- Input that used to give meaningless results or obscure errors is refused with a clear message: a frequency, source or filter radius that is negative,
  zero or not finite where it must not be, and metals (negative permittivity) in the optimizers.
- Fixed: with several `clusters`, `ldos_bound` always reported that it had converged. The bounds were valid either way.
- Example `finer_grid.jl`: finish a design with a few optimization steps on a finer grid, which wins back most of the LDOS that a high-Q design loses there.

## 0.5.0

- `Grid(map, L; edges)`: a grid in coordinates of your own, such as elliptic or graded ones. You give the formula from the coordinates to points in
  space; the lengths, the PML and the center follow from it. For scalar waves, H_z and sound, and for `Maxwell3D` with a PML on every side.
- `CylindricalGrid(R, H)`: `Maxwell3D` for 3D structures that are circularly symmetric around z, at the cost of a 2D problem. The dipole sits on the
  axis and points along it (`azimuthal_order = 0`) or across it (`azimuthal_order = 1`). Scalar waves and sound work too. New mask: `cylinder_mask`.
- `Grid(L; fine_box, coarsening = 2)`: full resolution around the design only, and coarser cells in the air and the PML. Two 3D Maxwell runs were 2.4 and 5.4
  times as fast.
- Less memory: only the part of the filter that a symmetric design needs is stored. With three mirrors in 3D a design takes a seventh of the memory
  and a third of the set-up time; on a `PolarGrid` with 8-fold teeth, about a ninth and a fourteenth. Results are the same.
- Fixed: an optimization that got stuck far from any resonance could end with `SingularException` instead of a result.

## 0.4.0

- `PolarGrid` and `RadialGrid`: polar coordinates for `ScalarHelmholtz`, `TEHelmholtz` and `AcousticHelmholtz`. `RadialGrid` optimizes
  circularly symmetric designs as a 1D problem. A [proof](proofs/README.md) in Lean covers why the matrices stay symmetric.
- Symmetries: rotations `:cN` for every N on a `PolarGrid(R; rotations = N)`, and any orthogonal matrix. `Maxwell3D` can use `:c4`. If the
  source shares only some of the design's symmetries, the field is now solved with those instead of on the full grid.
- Example `gearbox_2d.jl`: a disc with 8-fold teeth beats the best rings of the same size about 25 times in LDOS.
- Fixed: `ldos_bound(…; symmetric = true)` was too low, and thus no bound, for a source that changes sign under a mirror.

## 0.3.0

- The first optimization in a new session starts in a few seconds instead of about 40: the package is now compiled when it is installed, which takes
  about a minute longer.
- A [Python interface](python/README.md), with the same names and NumPy arrays.
- Fixed: an optimization could stop with `SingularException` when every pixel that moves the resonance was at 0 or 1.
- Fixed: `optimize_binary` could stop with `SingularException` on very coarse grids, where a binary design can have no interface
  in any pixel and thus no gradient.
- Fixed: `set_linear_solver!(:pardiso; threads = 1)` still used every core for small blocks, which made whole optimizations 4 to
  7 times slower. It now runs on one thread and is faster than UMFPACK.
- Fixed: `box_mask` and `ball_mask` could count a node on their edge as inside on one side only, and the design then failed with
  "not invariant". A node on the edge is now always outside.
- Fixed: a point outside the simulation box is an error in `point_source`; it was moved to the nearest node.
- Fixed: designs with `Maxwell3D`, `TEHelmholtz`, `AcousticHelmholtz` and `Elasticity2D` used one mean of the material in pixels cut
  by a surface, which is wrong for a field that crosses the surface. They now use an average that depends on the direction, like
  Meep. On a sphere with ε = 12 at resolution 16 the error of a mode's frequency falls from 5.0% to 2.5%; the linewidth of `H_z`
  modes of a disc now converges as the grid gets finer, where it was still 13–16% off at resolution 40; a vibrating disc at
  resolution 20 goes from 1.8% to 0.3% in frequency. `E_z` designs always had the right average.
- Changed: all equations but `Elasticity2D` correct the wave speed on the grid, so results converge sooner and differ from 0.2.0 at
  the same resolution. `correct_wave_speed = false` turns it off, for example `ScalarHelmholtz(grid; ω_pml, correct_wave_speed = false)`.
- Fixed: `optimize_binary` could return an early, poor design when the budget ended in the middle of a later, better pass.
- Changed: the optimizers no longer use the gradient of the detuning as a known steep direction, nor remember across stages
  that a resonance formed. In 2D the LDOS after 300 solves is 1.14 times higher on average, in 1D it is unchanged, and in 3D
  the runs vary too much to tell.
- Fixed: `optimize_gray` reported `:STALLED` when `leave` ended the run. It now reports `:LEFT`.
- Faster: the averages of a design in pixels cut by a surface are computed once per evaluation instead of four to six times. Small 2D
  optimizations of `TEHelmholtz` and `AcousticHelmholtz` take 15 to 25% less time, with the same results.
- Faster: the filter and the projection run once per group of mirrored pixels. A 3D optimization with three mirrors takes about
  a fifth less time at resolution 30.
- Faster: `optimize_binary` analyses the matrix pattern once instead of once per stage and no longer factorizes the best design of
  every stage again. Pardiso factorizations allocate no memory after the first.
- Faster: with a scalar wave or Maxwell's equations, `optimize_gray` and `optimize_binary` reach the same LDOS with about 40 % fewer
  pole solves. Lower `maxeval` accordingly.
- Faster: the set-up of a 3D problem with Pardiso analyses the matrix pattern once instead of once per sample frequency (10 to
  20 % less time at resolutions 30 and 36).

## 0.2.0

A rewrite of the package. The code of the paper (*Optics Express* 34(5), 7629) stays available as published at commit
[`8a0b588`](https://github.com/georg157/Uriel.jl/tree/8a0b58817b0f53a0f281217ae9c898c3a75260c7), and with bug fixes and tests at
tag [`paper-v1`](https://github.com/georg157/Uriel.jl/tree/paper-v1).

### Changes that break scripts

- The package was called TopologyOptimizationHelper.jl. Write `using Uriel` instead.
  In a clone of the repository, run `make clean` and `make install` once, because the package has a new UUID.
- The functions of the published code (`LDOS_Optimize`, `mod_LDOS_Optimize2d`, `Maxwell2d`, ...) are gone. Describe the problem
  with `Grid`, `DesignRegion` and `CavityProblem`, then call `optimize_gray` or `optimize_binary`. The
  [README](README.md#example) has a complete script.
- Julia 1.10 or newer is required.
- For users of the development version: `import Pardiso` no longer selects the Pardiso solver. Call
  `set_linear_solver!(:pardiso)`; without it the default, UMFPACK, is used. Pardiso is now installed with the package, on
  x86-64 machines together with MKL (about 540 MB).

### New

- Wave equations: 2D in either polarization, 3D full-vector Maxwell, acoustics and plane-stress elasticity.
- An optimizer that keeps the resonance at the target frequency without an eigensolve or a frequency constraint, and
  binary designs without a projection schedule.
- Mirror and rotation symmetry, fixed solid and void regions, and a filter radius.
- `ldos_bound`: upper bounds on the LDOS of any structure in the design region, for the scalar Helmholtz equation.
- Finite-difference tests of every gradient, a comparison with Meep, and Lean proofs of [some of the optimizer's properties](proofs/README.md).
- A website with the equations, the algorithms and tutorials, and `make` commands for all development tasks.

### Not tested

- macOS and Windows. CI runs on Linux only.
