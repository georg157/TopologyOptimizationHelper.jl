# `waves/` — the wave equations

↑ [`src/`](../README.md)

*Which* wave is being trapped. Light, sound and vibration obey different equations, but each can be
written with two sparse matrices that depend on the material `ε`:

```
K(ε) u = ω² M(ε) u            K: stiffness, M: mass, u: the field, ω: the frequency
```

Each file here builds `K` and `M` for one kind of wave, and their derivatives with respect to `ε`.
Nothing is solved. The solvers and optimizers only see `K` and `M`, which is why the same optimizer
designs a laser cavity and a mechanical resonator.

## Which one do I need?

| wave | type | what `ε` means |
|---|---|---|
| light in 1D; 2D with E out of plane; scalar waves in 3D | `ScalarHelmholtz` | permittivity |
| light in 2D with H out of plane | `TEHelmholtz` | permittivity |
| light in 3D, all components | `Maxwell3D` | permittivity |
| sound | `AcousticHelmholtz` | relative compressibility 1/κ |
| vibration of a 2D plate | `Elasticity2D` | fraction of stiff material |

`CavityProblem(grid, design, source, ω)` uses `ScalarHelmholtz`. For the others, build the wave first
and pass it instead of the grid:

```julia
using TopologyOptimizationHelper

ω = 2π
grid = Grid((3.0, 3.0); resolution = 12)
wave = TEHelmholtz(grid; ω_pml = ω)          # the PML is tuned for this frequency
design = DesignRegion(grid, box_mask(grid, (2.0, 2.0)); ε_max = 6, filter_radius = 0.1)
problem = CavityProblem(wave, design, point_source(grid, center(grid)), ω)
```

## How to add a wave type

You need its `K` and `M`, both **complex symmetric** (equal to their transpose, without conjugation).
Every gradient formula relies on that. Loss and PML make them complex, not Hermitian.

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
2. If `M` is diagonal, define `mass_matrix_is_diagonal` and `mass_diagonal`. Symmetry reduction needs them.
3. If the unknowns are not one per node, define `system_size` and `_source_nodes`, and `_orbits` to
   say how components change sign under a mirror.
4. Include the file in [`Waves.jl`](Waves.jl) and export the type there and in
   [`TopologyOptimizationHelper.jl`](../TopologyOptimizationHelper.jl).
5. Test that `K` and `M` are symmetric and that the gradient matches finite differences;
   [`test_maxwell.jl`](../../test/test_maxwell.jl) does both.

## Files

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
