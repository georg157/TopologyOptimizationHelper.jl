# Common tasks

Each section is independent and starts from

```@example howto
using Uriel
ω = 2π
grid = Grid((3.0, 3.0); resolution = 12)
region = box_mask(grid, (2.0, 2.0))
nothing # hide
```

## Length scale

`filter_radius` is the radius of the [conic filter](../algorithms.md#Filter-and-projection), in the length unit of the grid. Features
much smaller than it are suppressed.

```@example howto
coarse = DesignRegion(grid, region; ε_max = 6, filter_radius = 0.2, projection = TanhProjection(8.0))
nothing # hide
```

`optimize_binary` throws an error if the radius is zero. A radius below one grid spacing (here 1/12) has no effect.

## Fixed solid and void regions

`fixed_void` and `fixed_solid` take masks. Here a hole of radius 0.2 is kept around the source:

```@example howto
with_hole = DesignRegion(grid, region; ε_max = 6, filter_radius = 0.1, fixed_void = ball_mask(grid, 0.2))
length(with_hole), count(region)
```

Masks combine with `.&`, `.|` and `.!`.

## Coarser cells around the design

The waves in the air around a design are longer than those inside it, so they need fewer nodes. `fine_box` keeps the full
`resolution` only in a box around the center:

```@example howto
fine = Grid((3.0, 3.0); resolution = 12, fine_box = 2.0)
length(fine), length(grid)
```

The design keeps its nodes, so its design variables also work on the uniform grid. This helps most in 3D: a Maxwell problem with a design
of one wavelength in a box of 1.6 ran 2.4 times as fast at resolution 12 and 5.4 times at 16. In 2D it gains 1.2 to 1.4 times. Q
changed by 1 to 2%. Check the final design on a uniform grid.

## Symmetry

```@example howto
symmetric = DesignRegion(grid, region; ε_max = 6, filter_radius = 0.1, symmetry = (:mirror_x, :mirror_y))
length(symmetric), count(region)
```

The options are the mirrors `:mirror_x`, `:mirror_y`, `:mirror_z`, the rotations `:c2`, `:c3`, …, and orthogonal matrices such as
`[0 1; 1 0]` for the mirror in the diagonal. The [reduced problem](../algorithms.md#Symmetry-reduction) uses those that the source
shares, and each evaluation is several times faster. If it shares none, a message says that the full grid is used.

A square grid has only the rotations `:c2` and `:c4`. For a disc with N equal wedges use a polar grid:

```@example howto
disc = PolarGrid(1.5; resolution = 20, rotations = 5)
wedges = DesignRegion(disc, ball_mask(disc, 1.0); ε_max = 6, filter_radius = 0.1, symmetry = (:c5, :mirror_y))
length(wedges)
```

For some problems the best cavity breaks the symmetry; see the [Gearbox cavities](../citing.md#Related-work) paper and
the example [`gearbox_2d.jl`](https://github.com/georg157/Uriel.jl/blob/main/examples/gearbox_2d.jl).

## Your own coordinates

Give the formula that takes the coordinates to a point in space, the length of each coordinate and what bounds it. Elliptic coordinates, for
example, are a center line between two foci and an angle:

```@example howto
ellipse = Grid(
    (u, v) -> (0.5cosh(u) * cos(v), 0.5sinh(u) * sin(v)),
    (1.4, 2π);
    edges = (:center, :periodic),
    center = (0, π / 2),
)
disc = DesignRegion(ellipse, ball_mask(ellipse, 0.5); ε_max = 6, filter_radius = 0.1, symmetry = (:mirror_x, :mirror_y))
length(disc)
```

The rest works as on the other grids. [`Grid`](@ref) lists what a formula must satisfy.

## Other wave equations

Construct the wave equation and pass it in place of the grid:

```@example howto
wave = TEHelmholtz(grid; ω_pml = ω)
design = DesignRegion(grid, region; ε_max = 6, filter_radius = 0.1, projection = TanhProjection(8.0))
problem = CavityProblem(wave, design, point_source(grid, center(grid)), ω)
nothing # hide
```

[`Maxwell3D`](@ref) (with [`dipole_source`](@ref)), [`AcousticHelmholtz`](@ref) and [`Elasticity2D`](@ref)
(with [`point_force`](@ref)) work the same way. A point source in `TEHelmholtz` is a magnetic dipole, and in `AcousticHelmholtz` a
monopole.

A 3D structure that is circularly symmetric around the z axis, such as a disc or a stack of rings, is only a 2D problem on a
[`CylindricalGrid`](@ref). The dipole sits on the axis and points along it (`azimuthal_order = 0`) or across it (`azimuthal_order = 1`):

```@example howto
cylinder = CylindricalGrid(1.0, 1.2; resolution = 20)     # r < 1.0, 0 < z < 1.2
light = Maxwell3D(cylinder; ω_pml = ω, azimuthal_order = 0)
rings = DesignRegion(cylinder, cylinder_mask(cylinder, 0.9, 0.8); ε_max = 6, filter_radius = 0.1, symmetry = :mirror_z)
dipole = dipole_source(light, center(cylinder), 3)        # 3: along z
best = optimize_binary(CavityProblem(light, rings, dipole, ω), fill(0.5, length(rings)); maxeval = 60)
best.value                                                # times the LDOS of free space
```

## Upper bounds

[`ldos_bound`](@ref) computes a value that no structure in the region can exceed. At a single frequency it is finite only for a
lossy material:

```@example howto
small = DesignRegion(grid, box_mask(grid, (1.0, 1.0)); ε_max = 6 + 1e-2im)
limit, _ = ldos_bound(CavityProblem(grid, small, point_source(grid, center(grid)), ω))
limit
```

Compare it with `result.value`. The bound is not necessarily attainable, so a design far below it can still be optimal. See
[`ldos_bound`](../algorithms.md#Duality-bound) for measured gaps.

## Performance

1. Use symmetry if the source allows it.
2. In 3D or on fine 2D grids, select Pardiso, which replaces UMFPACK and uses every core (x86-64 Linux and Windows only):

   ```julia
   set_linear_solver!(:pardiso)
   ```

## Restarting

Pass the design variables of an earlier result as the start:

```@example howto
half = fill(0.5, length(design))
first_run = optimize_binary(problem, half; maxeval = 40)
second_run = optimize_binary(problem, first_run.p; maxeval = 40)
second_run.value >= 0.99 * first_run.value
```

## Finishing on a finer grid

A design with a high Q is tuned to its grid. On a finer grid the same design can lose most of its LDOS. A few more pole solves there bring
most of it back:

```julia
p = move(result.p, grid, fine_grid)
finished = optimize_gray(fine_problem, p; maxeval = 100)
```

`fine_problem` is the same cavity at twice the resolution with the projection `SubpixelProjection(Inf)`, which keeps the design binary, so
[`optimize_gray`](@ref) can be used. `move` gives each new node the value of the nearest old one. It is a few lines in the example
[`finer_grid.jl`](https://github.com/georg157/Uriel.jl/blob/main/examples/finer_grid.jl), which prints for a 3D cavity with ``ε = 12``:

| step | resolution | LDOS | Q |
|---|---|---|---|
| `optimize_binary`, 600 pole solves | 60 | 76 800 | 27 200 |
| moved, at its strongest resonance | 120 | 2 700 | 950 |
| 30 more pole solves | 120 | 72 800 | 28 800 |
| 100 more pole solves | 120 | 87 000 | 35 600 |

Start fine enough. Of 12 similar cavities moved from resolution 60 to 120, all had at least 80 % of their LDOS back after 100 pole
solves. Of 24 moved from 30 to 60, only 15 had. In full 3D this has not been measured.
