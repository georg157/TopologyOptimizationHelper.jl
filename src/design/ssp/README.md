# `design/ssp/`: subpixel-smoothed projection

↑ [`design/`](../README.md)

A projection that stays differentiable at β = ∞, so that binary designs can be optimized.

## The problem

Under an exact threshold a small change of the design has no effect until a pixel flips, so the gradient is zero
almost everywhere. The usual workaround is to increase the sharpness β gradually and stop at a finite value.
That requires a schedule and leaves some intermediate material.

## The method

A pixel crossed by a material interface takes the average over its area: if 30 % of it is solid, its value is
0.3. The material then changes smoothly as the interface moves, and the gradient is correct at β = ∞.

```
sharp threshold      0  0  0  1  1  1        no gradient
subpixel-smoothed    0  0  0.3  1  1  1      moving the edge moves this number
```

The distance from a pixel to the interface follows from the filtered density ρ̃ and its gradient, to first order
`(½ − ρ̃) / |∇ρ̃|`. Pixels closer than the smoothing radius (`radius_factor` pixels) are averaged. The method is due to
A. M. Hammond *et al.*, [arXiv:2503.20189](https://arxiv.org/abs/2503.20189) (2025).

## Limitations

- Pixels on an interface keep intermediate values, which represent an edge that falls between nodes.
- The gradient of ρ̃ is only useful if the design is filtered, so `optimize_binary` needs `filter_radius > 0`.
- The smoothing radius is a fraction of a pixel. The filter radius is separate: it is a physical length and sets
  the feature size.

## Example

`optimize_binary` switches to this projection automatically. To apply it directly:

```julia
using TopologyOptimizationHelper
using TopologyOptimizationHelper.Design.SSP: SubpixelProjection

grid = Grid((2.0, 2.0); resolution = 20)
design = DesignRegion(
    grid, box_mask(grid, (1.0, 1.0)); ε_max = 6, filter_radius = 0.2, projection = SubpixelProjection(Inf)
)
ε = real.(permittivity(design, rand(length(design))))
count(x -> 1 < x < 6, ε), count(x -> x in (1, 6), ε)      # boundary pixels, and purely binary ones
```

## Files

| file | contents |
|---|---|
| [`SSP.jl`](SSP.jl) | the module, its imports and exports |
| [`projection.jl`](projection.jl) | `SubpixelProjection` and its derivative |
| [`gradient.jl`](gradient.jl) | the gradient of the filtered density, from which the distance to the interface follows |
