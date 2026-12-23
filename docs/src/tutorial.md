# Get started

You will design a 2D cavity from random noise, read off how good it is, and check it. It takes about a
minute of computing.

You need Julia 1.10 or newer. Install the package once:

```
using Pkg
Pkg.add(url = "https://github.com/georg157/TopologyOptimizationHelper.jl")
```

## Step 1: describe the problem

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
source = point_source(grid, center(grid))           # an emitter in the middle
problem = CavityProblem(grid, design, source, ω)
length(design)                                      # how many numbers the optimizer chooses
```

Lengths are in wavelengths, and the speed of light is 1. The box is surrounded by an absorbing layer,
so light that leaves does not come back.

## Step 2: optimize

```@example tutorial
using Random
start = 0.4 .+ 0.2 .* rand(MersenneTwister(1), length(design))
result = optimize_binary(problem, start; maxeval = 300)
```

`maxeval` is the budget: the number of designs tried.

## Step 3: read the result

```@example tutorial
(LDOS = result.value, Q = result.Q, frequency = result.resonance.ω / ω)
```

- **LDOS** is how much more light the emitter gives off than in empty space.
- **Q** is the quality factor: the light rings for about Q/2π periods before most of it is gone.
- **frequency** is the resonance divided by the target. The real part should be 1; the small negative
  imaginary part is the leak.

The structure itself is `result.ε`, a plain matrix. Count the pixels that are neither air nor solid:

```@example tutorial
ε = real.(result.ε)
between = count(x -> 1.01 < x < 5.99, ε)
(between = between, solid = count(>=(5.99), ε))
```

The ones in between sit on edges: a pixel cut by an edge takes the average of both sides. Everything
else is solid or empty. To look at the design, plot `ε` with any package, for example `heatmap(ε)`
in Plots.jl.

## Finish on a finer grid

Fifteen nodes per wavelength is enough to explore, not to trust. Copy the design to a grid twice as fine
and look at it again:

```@example tutorial
using TopologyOptimizationHelper.Design: transfer_design

fine = Grid((3.0, 3.0); resolution = 30)
fine_design = DesignRegion(
    fine, box_mask(fine, (2.0, 2.0)); ε_min = 1, ε_max = 6 + 1e-4im, filter_radius = 0.1,
    projection = TanhProjection(8.0), symmetry = (:mirror_x, :mirror_y),
)
fine_problem = CavityProblem(fine, fine_design, point_source(fine, center(fine)), ω)
p = transfer_design(design, fine_design, result.p)
mode = resonance(ScalarHelmholtz(fine; ω_pml = ω), permittivity(fine_design, p), ω)
(Q = quality_factor(mode), frequency = mode.ω / ω)
```

The copy is off target and its Q is far lower. That is expected: a sharp resonance notices a shift of
one part in Q, and the coarse grid gets the frequency wrong by a few percent. So use the copy as the
*start* of a run on the fine grid:

```@example tutorial
fine_result = optimize_binary(fine_problem, p; maxeval = 150)
```

The value to quote is this one. Repeat with a still finer grid until it stops changing much.

## What you built

A structure that traps light at a frequency you chose, with features no smaller than you allowed. Next:

- [How to ...](howto.md) change the material, the wave or the shape.
- [The method](method.md): why it can find such sharp resonances.
- The [examples](https://github.com/georg157/TopologyOptimizationHelper.jl/tree/main/examples) for 3D,
  sound and vibrations.
