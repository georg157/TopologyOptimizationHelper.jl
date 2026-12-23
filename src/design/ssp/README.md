# `design/ssp/` — subpixel-smoothed projection

↑ [`design/`](../README.md)

A sharp threshold has no gradient: a pixel is solid or empty, and a small change in the design does
nothing. Here a pixel that the material interface cuts takes the average over its area instead, so
moving the interface changes the material smoothly. The design is exactly binary away from
interfaces (β = ∞) and can still be optimized. After Hammond et al.

| file | contents |
|---|---|
| [`SSP.jl`](SSP.jl) | the module: what it uses and offers |
| [`projection.jl`](projection.jl) | `SubpixelProjection` and its derivative |
| [`gradient.jl`](gradient.jl) | the slope of the filtered density, which says how far the interface is |
