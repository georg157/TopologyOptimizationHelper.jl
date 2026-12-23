# `design/ssp/` — subpixel-smoothed projection

↑ [`design/`](../README.md)

This is what makes it possible to optimize a design that is already binary.

## The problem

Threshold a design sharply and every pixel is solid or empty. Change the design a little and nothing
happens, until a pixel suddenly flips. The gradient is zero almost everywhere, so an optimizer has
nothing to follow. The usual way out is to raise the sharpness β slowly and stop before it is infinite,
which leaves a schedule to tune and a design that is not quite binary.

## The approach

Look at the pixels the material boundary passes through. Give such a pixel the *average* over its area:
if the boundary covers 30 % of it, the pixel is 30 % material. Now moving the boundary a little changes
the material a little, and the gradient is right even at β = ∞.

```
sharp threshold      0  0  0  1  1  1        no gradient
subpixel-smoothed    0  0  0.3  1  1  1      moving the edge moves this number
```

To know where the boundary crosses a pixel, take the filtered density ρ̃ and its slope: the boundary is
about `(½ − ρ̃) / |∇ρ̃|` away. If that is within the smoothing radius, `radius_factor` pixels, the pixel
is averaged. This follows the method of Hammond and co-workers.

## Trade-offs

- Pixels on the boundary keep in-between values. That is not leftover gray: it is how a grid represents
  an edge that falls between nodes.
- The slope only exists if the design is filtered, so `optimize_binary` needs `filter_radius > 0`.
- The radius is a fraction of a *pixel*. It is not the filter radius, which is a physical length and sets
  the feature size.

## Example

`optimize_binary` switches to this projection by itself. To see it act:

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
| [`SSP.jl`](SSP.jl) | the module: what it uses and offers |
| [`projection.jl`](projection.jl) | `SubpixelProjection` and its derivative |
| [`gradient.jl`](gradient.jl) | the slope of the filtered density, which says how far the interface is |
