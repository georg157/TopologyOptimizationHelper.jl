# `test/`: test suite

↑ [Repository root](../README.md) · ↓ [`typecheck/`](typecheck/README.md)

Run with `make test`. The tests themselves take 2–3 minutes on GitHub's machines.

| file | what it checks |
|---|---|
| [`runtests.jl`](runtests.jl) | entry point, includes everything below |
| [`fd_utils.jl`](fd_utils.jl) | `check_gradient`: analytic vs. central finite differences along random directions |
| [`legacy_reference.jl`](legacy_reference.jl) | verbatim `Maxwell1d`/`Maxwell2d` from the published code, for regression |
| [`test_grid.jl`](test_grid.jl) | grid sizes, coordinates, masks, sources |
| [`test_meep.jl`](test_meep.jl) | frequency and Q of a ring resonator match Meep |
| [`test_physics.jl`](test_physics.jl) | operators equal the published code (1D exactly; 2D where the PML bug vanishes, dpml = 1), complex symmetry, vacuum LDOS vs. 1D/2D Green's functions, PML convergence |
| [`test_design.jl`](test_design.jl) | filter partition of unity / no wrap-around, interpolation, background preservation, symmetry (mirror / C2 / C4 orbits, invariance of ε, rejection of asymmetric masks), fixed solid/void regions, annulus mask |
| [`test_symmetry_reduction.jl`](test_symmetry_reduction.jl) | the symmetry-reduced problem equals the full grid (C2v, mirror, C4; TE, acoustic, elastic): LDOS, resonances, pole-objective value and gradient, finite-difference gradients, full-grid result fields, the bound; no reduction for asymmetric sources or backgrounds |
| [`test_resonance.jl`](test_resonance.jl) | shift-invert Arnoldi vs. dense eigensolver, Fabry–Pérot Q > 10⁷ |
| [`test_gradients.jl`](test_gradients.jl) | **every gradient**: LDOS wrt ε (real/complex directions and sources) and ω, bandwidth-averaged LDOS at complex ω, all projections × filters in 1D/2D, symmetry-reduced variables, the Padé source pole (holomorphic), the pole objective (gray and binary), the detuning gradient, the ridge tangent with bound pixels, the retraction, the `leave` rule and `optimize_binary` |
| [`test_solvers.jl`](test_solvers.jl) | reuse of the symbolic analysis, UMFPACK and Pardiso backends (one and several right-hand sides), averaged LDOS = Lorentzian quadrature and its saturation at Q ≈ 4·10⁷ |
| [`test_polar.jl`](test_polar.jl) | `PolarGrid`, `RadialGrid`: exact LDOS and modes of a disc, agreement with each other and with a square grid, complex symmetry, gradients (finite differences), an optimization on each |
| [`test_fine_box.jl`](test_fine_box.jl) | `Grid(…; fine_box)`: the design keeps its nodes, orbits and filter; complex symmetry, vacuum LDOS, LDOS of a design and Q of an optimized one against the uniform grid; symmetry reduction, gradients (finite differences) |
| [`test_cylindrical.jl`](test_cylindrical.jl) | `CylindricalGrid`: LDOS of free space and exact spheres for both dipoles, the full 3D solver, the wave-speed correction, complex symmetry, `:mirror_z`, gradients (finite differences), an optimization |
| [`test_maxwell.jl`](test_maxwell.jl) | `Maxwell3D`: complex symmetry, fixed sparsity pattern, ∇×∇φ = 0 through the PML, vacuum dipole LDOS vs. Im G = ω/6π, the mass derivative, LDOS / source-pole / pole-objective gradients (finite differences), resonances |
| [`test_optimize.jl`](test_optimize.jl) | `lbfgs_box` on a stiff quadratic (KKT), `optimize_gray` in 1D, graceful stop at round-off Q, `optimize_binary` returns a binary design on target |
| [`test_bounds.jl`](test_bounds.jl) | the LDOS bound (also on 3D symmetry orbits) holds for extreme, random and optimized designs (lossless/lossy, three windows), lossless single-frequency gives `Inf`, more clusters never loosen it, exact dual gradient and Hessian (finite differences) and convexity, the seed design |
| [`architecture.jl`](architecture.jl) / [`test_architecture.jl`](test_architecture.jl) | the file dependency graph of `src/` has no cycles; every documented directory has a README and CLAUDE.md whose ↑/↓ links form a tree; all relative doc links resolve; no plotting dependency. Runs standalone: `julia test/architecture.jl` |
| [`test_quality.jl`](test_quality.jl) | Aqua lint (+ JET when installed); alone: `make lint` |
| [`lint/`](lint/Project.toml) | the environment of `make lint` and `make fmt`, and the formatter script [`fmt.jl`](lint/fmt.jl) |
