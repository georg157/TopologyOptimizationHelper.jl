# `test/` — test suite

↑ [Repository root](../README.md) · ↓ [`typecheck/`](typecheck/README.md)

Run with `julia --project -e 'using Pkg; Pkg.test()'` (≈ 1–2 min).

| file | what it checks |
|---|---|
| [`runtests.jl`](runtests.jl) | entry point, includes everything below |
| [`fd_utils.jl`](fd_utils.jl) | `check_gradient`: analytic vs. central finite differences along random directions |
| [`legacy_reference.jl`](legacy_reference.jl) | verbatim paper-v1 `Maxwell1d`/`Maxwell2d`, for regression |
| [`test_grid.jl`](test_grid.jl) | grid sizes, coordinates, masks, sources |
| [`test_physics.jl`](test_physics.jl) | operators equal paper-v1 (1D exactly; 2D where the PML bug vanishes, dpml = 1), complex symmetry, vacuum LDOS vs. 1D/2D Green's functions, PML convergence |
| [`test_design.jl`](test_design.jl) | filter partition of unity / no wrap-around, interpolation, background preservation, symmetry (mirror / C2 / C4 orbits, invariance of ε, rejection of asymmetric masks), fixed solid/void regions, annulus mask |
| [`test_symmetry_reduction.jl`](test_symmetry_reduction.jl) | the symmetry-reduced problem equals the full grid (C2v, mirror, C4): LDOS, resonances, values and gradients of every objective, finite-difference gradients, full-grid result fields, the bound; no reduction for asymmetric sources or backgrounds |
| [`test_resonance.jl`](test_resonance.jl) | shift-invert Arnoldi vs. dense eigensolver, mode tracking across a nearby mode, Fabry–Pérot Q > 10⁷ |
| [`test_gradients.jl`](test_gradients.jl) | **every gradient**: LDOS wrt ε (real/complex directions and sources) and ω, Re/Im ω₀, bandwidth-averaged LDOS at complex ω, modal LDOS (eigenvector sensitivity), all projections × filters in 1D/2D, symmetry-reduced variables, and end-to-end objective + constraint for all objectives, log-scaling and mode rules in 1D and 2D |
| [`test_solvers.jl`](test_solvers.jl) | shifted solves vs. direct LU (incl. a Q ≈ 4·10⁷ cavity and the refactorization fallback), modal LDOS = LDOS at high Q, averaged LDOS = Lorentzian quadrature and its saturation at Q ≈ Q_bw, fast mode tracking = full overlap rule, one reused factorization per evaluation, threaded multistart = sequential |
| [`test_optimize.jl`](test_optimize.jl) | every optimizer configuration (AL with CCSAQ/MMA/L-BFGS/TNEWTON, SLSQP, CCSAQ/MMA inequalities, NLopt AUGLAG), argument validation, averaged LDOS without eigensolves, bandwidth continuation, graceful `:PRECISION_LIMIT` stop, successive refinement |
| [`test_bounds.jl`](test_bounds.jl) | the LDOS bound holds for extreme, random and optimized designs (lossless/lossy, three windows), lossless single-frequency gives `Inf`, more clusters never loosen it, exact dual gradient and Hessian (finite differences) and convexity, the seed design |
| [`architecture.jl`](architecture.jl) / [`test_architecture.jl`](test_architecture.jl) | `src/` files form a strict stack in include order (no upward references, so no cycles); every documented directory has a README and CLAUDE.md whose ↑/↓ links form a tree; all relative doc links resolve. Runs standalone: `julia test/architecture.jl` |
| [`test_quality.jl`](test_quality.jl) | Aqua lint (+ JET when installed) |
