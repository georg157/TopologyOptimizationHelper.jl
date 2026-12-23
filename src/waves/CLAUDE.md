# CLAUDE.md — src/waves/

↑ [src/CLAUDE.md](../CLAUDE.md) · human docs: [README.md](README.md)

- A wave type defines the interface in `interface.jl`, plus `_orbits` to get symmetry reduction and
  `_source_nodes` if its unknowns are not one per node.
- `ScalarHelmholtz.system_matrix` writes into a copy of `K.nzval` at cached diagonal
  positions, which keeps the sparsity pattern fixed. Keep it that way: every factorization
  after the first reuses the symbolic analysis (`lu!`, Pardiso's numeric phase).
- Design-dependent stiffness (ScalarWave, Elasticity2D) is a `LinearStiffness`: K(ε) = Σθ_f K_f
  with nzval = Φθ, built once. Assembly is a mat-vec, and VJPs go through Φᵀ. Gradients of
  several bilinear terms go through `_bilinear_vjp` in one pass (diagonal M needs only a.*c).
  A new physics with such a K implements `_linear_stiffness`, `_stiffness_coefficients`,
  `_coefficients_vjp`, and gets symmetry reduction and the fast path for free.
- `Maxwell3D` (maxwell.jl): the PML is UPML material tensors around an unstretched curl, so
  K = Cᵀdiag(μ̃⁻¹)C is symmetric by construction. Stretching the curl instead breaks symmetry.
