# Function reference

The names a script needs, in the order you would use them.

```@docs
TopologyOptimizationHelper
```

## Box, shapes and sources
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

## Waves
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

## Checking a structure
```@docs
ldos
resonance
quality_factor
ldos_bound
set_linear_solver!
```
