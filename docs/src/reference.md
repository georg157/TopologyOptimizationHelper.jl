# Exported functions

The 25 exported names, in the order of a typical script.

```@docs
TopologyOptimizationHelper
```

## Grid, masks and sources
```@docs
Grid
center
box_mask
ball_mask
annulus_mask
point_source
dipole_source
point_force
```

## Wave equations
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
```@docs
CavityProblem
optimize_binary
optimize_gray
CavityResult
```

## Analysis and solvers
```@docs
ldos
resonance
quality_factor
ldos_bound
set_linear_solver!
```
