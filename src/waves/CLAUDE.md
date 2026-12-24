# CLAUDE.md — src/waves/

↑ [src/CLAUDE.md](../CLAUDE.md) · human docs: [README.md](README.md)

The wave equations: from a material `ε` to the sparse matrices `K(ε)` and `M(ε)`. Read this before adding
a wave type or changing an operator.

## Context
- Entry file: `Waves.jl`. Uses `grid/`. Used by `solve/`, `optimize/` and `bounds/`.
- `interface.jl` is the contract: five functions every wave type defines, plus optional ones with
  defaults. Generic code calls only those.
- Units: c = 1, ω = 2π/λ, fields go as e^{-iωt}, so leaky modes have Im ω₀ < 0.
- The PML is stretched at a fixed `ω_pml`, which keeps K independent of ω and the resonance problem
  linear in ω². Pass the design frequency.
- `a, c` in `stiffness_vjp(prob, ε, a, c)` are fields; the result is the plain (holomorphic) derivative of
  `aᵀK(ε)c`, transposed and never conjugated.

## Rules
- K and M must be complex symmetric (`transpose`, not `'`). A new operator that is not breaks every
  gradient silently, so test the symmetry first.
- A wave type defines the interface in `interface.jl`, plus `_unknowns` to get symmetry reduction and
  `_source_nodes` if its unknowns are not one per node.
- `ScalarHelmholtz.system_matrix` writes into a copy of `K.nzval` at cached diagonal
  positions, which keeps the sparsity pattern fixed. Keep it that way: every factorization
  after the first reuses the symbolic analysis (`lu!`, Pardiso's numeric phase).
- Design-dependent stiffness (ScalarWave, Elasticity2D) is a `LinearMatrix`: K(ε) = Σθ_f K_f
  with nzval = Φθ, built once. Assembly is a mat-vec, and VJPs go through Φᵀ. Gradients of
  several bilinear terms go through `_bilinear_vjp` in one pass (diagonal M needs only a.*c).
  A new physics with such a K implements `_linear_stiffness`, `_node_stiffness`, `_node_stiffness_vjp` and `_node_mass`
  (linear_matrix.jl), plus `material` for designs, and gets symmetry reduction and the fast path for free.
- Wave-speed correction (`correct_wave_speed`): ε(1 − cε) in `ScalarHelmholtz` and `Maxwell3D`, a + c m in `ScalarWave`, with
  the same c = `_wave_speed_constant`. It is a choice: it stands in for a finer grid. `Elasticity2D` has none, since its two
  wave speeds need two constants.
- The average at surfaces is not a choice. With one mean for every direction the scheme is wrong there: in 3D worse
  than no smoothing at all (benchmark/README.md, "Sphere"), for H_z 18–20 % and for vibrations 16 % off in linewidth on fine
  grids. Never bring that mean back for designs. `Elasticity2D` has its own form: the harmonic mean of E for every strain except
  the one along the surface, which feels the mean (elasticity.jl).
- `Maxwell3D` has a mass that is not diagonal: M = Σθ_f M_f is a `LinearMatrix` (`_linear_mass`) on the pattern of K.
- `Maxwell3D` (maxwell.jl): the PML is UPML material tensors around an unstretched curl, so
  K = Cᵀdiag(μ̃⁻¹)C is symmetric by construction. Stretching the curl instead breaks symmetry.
- `Maxwell3D{2}` (maxwell_cylindrical.jl) differs in the constructor, `dipole_source` and `_unknowns` only. Nothing on the axis may enter its curl:
  with a cell for E_r there, the first cells no longer fit together and the LDOS of a dipole across the axis came out 30 % low on every grid.

## Tests that guard this
`test/test_physics.jl` (scalar), `test/test_scalar_wave.jl` (TE, sound), `test/test_elasticity.jl`,
`test/test_maxwell.jl`, `test/test_cylindrical.jl`, `test/test_meep.jl` (frequency and Q against another code),
`test/test_gradients.jl` (finite differences).

## Common changes
- **New wave type:** follow "Adding a wave equation" in README.md; every step there is required.
- **Faster assembly:** keep the sparsity pattern the same for every ε, or the reused symbolic
  factorization is wrong.
