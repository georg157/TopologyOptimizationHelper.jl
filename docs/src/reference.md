# Reference

The exported functions and types, in the order of a typical script.

| step | functions |
|:---|:---|
| Set up the grid | [`Grid`](@ref), [`center`](@ref) |
| Mark regions | [`box_mask`](@ref), [`ball_mask`](@ref), [`annulus_mask`](@ref) |
| Place a source | [`point_source`](@ref), [`dipole_source`](@ref), [`point_force`](@ref) |
| Choose the wave equation | [`ScalarHelmholtz`](@ref), [`TEHelmholtz`](@ref), [`Maxwell3D`](@ref), [`AcousticHelmholtz`](@ref), [`Elasticity2D`](@ref) |
| Describe the design | [`DesignRegion`](@ref), [`TanhProjection`](@ref), [`permittivity`](@ref) |
| Optimize | [`CavityProblem`](@ref), [`optimize_binary`](@ref), [`optimize_gray`](@ref), [`CavityResult`](@ref) |
| Analyze a structure | [`ldos`](@ref), [`resonance`](@ref), [`quality_factor`](@ref), [`ldos_bound`](@ref) |
| Choose the linear solver | [`set_linear_solver!`](@ref) |

## Grid
```@docs
Grid
center
```

## Regions
Masks are Boolean arrays of `size(grid)`. Combine them with `.&`, `.|` and `.!`.

```@docs
box_mask
ball_mask
annulus_mask
```

## Sources
```@docs
point_source
dipole_source
point_force
```

## Wave equations
The equations are in the [Introduction](introduction.md). Pass one of these to [`CavityProblem`](@ref) as `physics`.

```@docs
ScalarHelmholtz
TEHelmholtz
Maxwell3D
AcousticHelmholtz
Elasticity2D
```

## Designs
```@docs
DesignRegion
TanhProjection
permittivity
```

## Optimization
The methods are described under [Algorithms](algorithms.md).

```@docs
CavityProblem
optimize_binary
optimize_gray
CavityResult
```

## Analysis
`ε` is a permittivity vector, for example from [`permittivity`](@ref) or `vec(result.ε)`.

```@docs
ldos
resonance
quality_factor
ldos_bound
```

## Linear solver
```@docs
set_linear_solver!
```
