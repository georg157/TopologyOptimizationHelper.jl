# `waves/` — the wave equations

↑ [`src/`](../README.md)

Which wave is being trapped. Given a material `ε`, each file builds the matrices of
`K(ε)u = ω²M(ε)u` for one kind of wave, and their derivatives. Nothing is solved here.

| file | contents |
|---|---|
| [`Waves.jl`](Waves.jl) | the module: what it uses and offers |
| [`interface.jl`](interface.jl) | `AbstractResonanceProblem`: the five functions a wave type must define, and defaults for the rest |
| [`helmholtz.jl`](helmholtz.jl) | `ScalarHelmholtz`: E_z in 2D, light in 1D, scalar waves in 3D |
| [`scalar_wave.jl`](scalar_wave.jl) | `TEHelmholtz` (H_z) and `AcousticHelmholtz`, through the general `ScalarWave` |
| [`elasticity.jl`](elasticity.jl) | `Elasticity2D`: plane-stress mechanical resonators, `point_force` |
| [`maxwell.jl`](maxwell.jl) | `Maxwell3D`: full-vector light on a Yee grid, `dipole_source` |
| [`pml.jl`](pml.jl) | the Laplacian with an absorbing boundary |
| [`linear_stiffness.jl`](linear_stiffness.jl) | fast assembly when the design changes `K` |

## Adding a new wave type

Subtype `AbstractResonanceProblem` and implement `stiffness`, `mass`, `stiffness_vjp`,
`mass_vjp` and `parameter_length` (see the docstring in
[`interface.jl`](interface.jl)). The solvers and optimizers then work unchanged. The method follows Optics Express
34(5), 7629; the physics-agnostic form is what makes it transferable (acoustics, elasticity,
quantum wells; see the roadmap in the root README).
