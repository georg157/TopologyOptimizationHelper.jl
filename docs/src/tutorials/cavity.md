# A 2D cavity

This tutorial optimizes a 2D cavity (``E_z`` polarization) for a point source at its centre, from a random start to a
binary design, and evaluates the result. It takes about a minute of computing. For installation see
[Home](../index.md#Installation).

## Problem definition

```@example tutorial
using TopologyOptimizationHelper

ω = 2π                                              # target frequency: one wavelength is 1
grid = Grid((3.0, 3.0); resolution = 15)            # a 3 × 3 wavelength box, 15 nodes per wavelength
design = DesignRegion(
    grid,
    box_mask(grid, (2.0, 2.0));                     # the part that may change
    ε_min = 1,                                      # air ...
    ε_max = 6 + 1e-4im,                             # ... or dielectric, with a little loss
    filter_radius = 0.1,                            # sets the smallest feature
    projection = TanhProjection(8.0),
    symmetry = (:mirror_x, :mirror_y),
)
source = point_source(grid, center(grid))           # point source at the centre
problem = CavityProblem(grid, design, source, ω)
length(design)                                      # degrees of freedom, one per symmetry orbit
```

With ``ω = 2π`` lengths are in vacuum wavelengths ([Units](../introduction.md#Units)). A PML of thickness 0.5 is added
outside the 3 × 3 domain. The imaginary part of `ε_max` limits ``Q`` to about ``6 × 10^4`` for a mode confined to the dielectric.

## Optimization

```@example tutorial
using Random
start = 0.4 .+ 0.2 .* rand(MersenneTwister(1), length(design))
result = optimize_binary(problem, start; maxeval = 300)
```

`maxeval` is the budget in pole solves, each one matrix factorization ([details](../algorithms.md#optimize_gray)). [`optimize_binary`](../algorithms.md#optimize_binary) divides it among the gray,
ramp and binary stages. The return code `MAXEVAL_REACHED` is normal.

## Results

```@example tutorial
(LDOS = result.value, Q = result.Q, frequency = result.resonance.ω / ω)
```

- `LDOS` is the enhancement over vacuum at the resonance frequency.
- `Q` is the quality factor; the energy decays by a factor ``e`` in ``Q/2π`` periods.
- `frequency` is the complex ``ω_0`` divided by the target. Its real part should be 1, and its imaginary part is ``-1/2Q``.

The permittivity is `result.ε`, a matrix of `size(grid)`. The number of nodes with intermediate values is

```@example tutorial
ε = real.(result.ε)
between = count(x -> 1.01 < x < 5.99, ε)
(between = between, solid = count(>=(5.99), ε))
```

They lie on interfaces, where [subpixel smoothing](../algorithms.md#Subpixel-smoothed-projection) averages the two materials. All other
nodes have exactly ``ε_{\min}`` or ``ε_{\max}``. To plot the design, use for example `heatmap(ε)` from Plots.jl.

## Convergence with resolution

At 15 nodes per wavelength the resonance frequency is off by a few percent. For a final design, set
`resolution = 30` or more and optimize again.

## Further examples

[Common tasks](tasks.md) covers other wave equations, constraints and bounds. The
[`examples/`](https://github.com/georg157/TopologyOptimizationHelper.jl/tree/main/examples) folder has complete scripts for 1D, 3D,
full-vector Maxwell, acoustic and elastic cavities.
