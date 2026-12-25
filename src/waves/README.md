# `waves/`: the wave equations

↑ [`src/`](../README.md)

Every wave equation in the package is discretized into two sparse matrices that depend on the material `ε`:

```
K(ε) u = ω² M(ε) u            K: stiffness, M: mass, u: the field, ω: the frequency
```

Each file here builds `K` and `M` for one equation, and their derivatives with respect to `ε`. The solvers and
optimizers use only these matrices, so they apply to every equation unchanged. The continuous equations are in the
[Introduction](../../docs/src/introduction.md) of the manual.

## Available equations

| wave | type | meaning of `ε` |
|---|---|---|
| light in 1D; 2D with E out of plane; scalar waves in 3D | `ScalarHelmholtz` | permittivity |
| light in 2D with H out of plane | `TEHelmholtz` | permittivity |
| light in 3D, all components | `Maxwell3D` | permittivity |
| sound | `AcousticHelmholtz` | relative compressibility 1/κ |
| in-plane vibration of a thin plate | `Elasticity2D` | fraction of stiff material |

`CavityProblem(grid, design, source, ω)` uses `ScalarHelmholtz`. For the others, construct the wave equation
and pass it in place of the grid:

```julia
using Uriel

ω = 2π
grid = Grid((3.0, 3.0); resolution = 12)
wave = TEHelmholtz(grid; ω_pml = ω)          # the PML is tuned for this frequency
design = DesignRegion(grid, box_mask(grid, (2.0, 2.0)); ε_max = 6, filter_radius = 0.1)
problem = CavityProblem(wave, design, point_source(grid, center(grid)), ω)
```

## Adding a wave equation

`K` and `M` must be **complex symmetric** (equal to their transpose, without conjugation), because every gradient
formula relies on it. Loss and PML make them complex and not Hermitian.

1. Subtype `AbstractResonanceProblem` in a new file here and define the five functions in
   [`interface.jl`](interface.jl):

   | function | returns |
   |---|---|
   | `stiffness(prob, ε)` | `K(ε)`, sparse, with the same pattern for every `ε` |
   | `mass(prob, ε)` | `M(ε)` |
   | `stiffness_vjp(prob, ε, a, c)` | the derivative of `aᵀK(ε)c` with respect to `ε` |
   | `mass_vjp(prob, ε, a, c)` | the derivative of `aᵀM(ε)c` with respect to `ε` |
   | `parameter_length(prob)` | the length of `ε` |

   [`helmholtz.jl`](helmholtz.jl) is the shortest complete example.
2. If `M` is diagonal, define `mass_matrix_is_diagonal` and `mass_diagonal`. Symmetry reduction needs them, and a
   `K` that is fixed or a `LinearMatrix` (`_linear_stiffness`).
3. If the unknowns are not one per node, define `system_size` and `_source_nodes`. For symmetry
   reduction define `_unknowns`: where each unknown is, and along which axis it points if it is a vector component.
4. Include the file in [`Waves.jl`](Waves.jl) and export the type there and in
   [`Uriel.jl`](../Uriel.jl).
5. Test that `K` and `M` are symmetric and that the gradient matches finite differences;
   [`test_maxwell.jl`](../../test/test_maxwell.jl) does both.

## Files

| file | contents |
|---|---|
| [`Waves.jl`](Waves.jl) | the module, its imports and exports |
| [`interface.jl`](interface.jl) | `AbstractResonanceProblem`: the five functions a wave type must define, and defaults for the rest |
| [`helmholtz.jl`](helmholtz.jl) | `ScalarHelmholtz`: E_z in 2D, light in 1D, scalar waves in 3D |
| [`scalar_wave.jl`](scalar_wave.jl) | `TEHelmholtz` (H_z) and `AcousticHelmholtz`, through the general `ScalarWave` |
| [`elasticity.jl`](elasticity.jl) | `Elasticity2D`: plane-stress mechanical resonators, `point_force` |
| [`maxwell.jl`](maxwell.jl) | `Maxwell3D`: full-vector light on a Yee grid, `dipole_source` |
| [`maxwell_cylindrical.jl`](maxwell_cylindrical.jl) | `Maxwell3D` on a `CylindricalGrid`: the same equations around an axis, on (r, z) |
| [`pml.jl`](pml.jl) | the Laplacian with an absorbing boundary |
| [`linear_matrix.jl`](linear_matrix.jl) | fast assembly when the design changes `K` |
