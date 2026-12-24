# Overview

Every exported function and type, in the order of a typical script. For complete scripts see the
[tutorials](tutorials/cavity.md).

## [Grid, regions and sources](reference/setup.md)

| | |
|:---|:---|
| [`Grid`](@ref) | the computational domain and its absorbing layer |
| [`center`](@ref) | coordinates of the center of the grid |
| [`box_mask`](@ref) | nodes inside a box |
| [`ball_mask`](@ref) | nodes inside a ball, disk or interval |
| [`annulus_mask`](@ref) | nodes inside a ring or shell |
| [`cylinder_mask`](@ref) | nodes inside a cylinder along z |
| [`point_source`](@ref) | point source for the scalar equations |
| [`dipole_source`](@ref) | electric dipole for `Maxwell3D` |
| [`point_force`](@ref) | point force for `Elasticity2D` |

## [Wave equations](reference/waves.md)

| | |
|:---|:---|
| [`ScalarHelmholtz`](@ref) | ``E_z`` polarization in 2D, layered stacks in 1D, scalar waves in 3D |
| [`TEHelmholtz`](@ref) | ``H_z`` polarization in 2D, layered stacks in 1D |
| [`Maxwell3D`](@ref) | full-vector Maxwell equations in 3D |
| [`AcousticHelmholtz`](@ref) | pressure acoustics |
| [`Elasticity2D`](@ref) | plane-stress elasticity in 2D |

## [Designs and optimization](reference/optimization.md)

| | |
|:---|:---|
| [`DesignRegion`](@ref) | what may change, and the constraints on it |
| [`TanhProjection`](@ref) | pushes a design toward two materials |
| [`permittivity`](@ref) | the material of a given design |
| [`CavityProblem`](@ref) | the problem to optimize |
| [`optimize_binary`](@ref) | optimize a design made of two materials |
| [`optimize_gray`](@ref) | optimize a design with intermediate materials |
| [`CavityResult`](@ref) | what the optimizers return |

## [Analysis and solvers](reference/analysis.md)

| | |
|:---|:---|
| [`ldos`](@ref) | LDOS of a structure |
| [`resonance`](@ref) | frequency and field of a mode |
| [`quality_factor`](@ref) | ``Q`` of a mode |
| [`ldos_bound`](@ref) | upper bound on the LDOS of any design |
| [`set_linear_solver!`](@ref) | switch between UMFPACK and Pardiso |
