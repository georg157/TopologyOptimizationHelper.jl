# TopologyOptimizationHelper.jl

[![CI](https://github.com/georg157/TopologyOptimizationHelper.jl/actions/workflows/CI.yml/badge.svg)](https://github.com/georg157/TopologyOptimizationHelper.jl/actions/workflows/CI.yml)

**Design structures that trap waves.** Give it a region of space, two materials and a frequency.
It decides, pixel by pixel, where the material should go so that a wave of that frequency stays
trapped as long and as tightly as possible. The result is a *resonant cavity*: what a laser, a
single-photon source or a mechanical resonator is built around.

The search has as many unknowns as the region has pixels (thousands), uses exact gradients, and
ends with a design that is solid or empty everywhere, not gray. You choose the smallest feature
size. There is no schedule to tune.

This is the code behind two papers:

* **Eigenvalue-accelerated LDOS optimization of high-Q optical resonances**, Optics Express 34(5),
  7629 (2026): [article](https://opg.optica.org/oe/fulltext.cfm?uri=oe-34-5-7629) ·
  [arXiv:2511.16643](https://arxiv.org/abs/2511.16643)
* **Gearbox cavities: Ultrahigh wave confinement via broken rotational symmetry**:
  [arXiv:2610.42003](https://arxiv.org/abs/2610.42003)

## Install

Julia 1.10 or newer:

```
using Pkg
Pkg.add(url = "https://github.com/georg157/TopologyOptimizationHelper.jl")
```

## Quick start

A 2D light cavity, from random noise to a binary design:

```julia
using TopologyOptimizationHelper

ω = 2π                                              # wavelength 1, speed of light 1
grid = Grid((3.0, 3.0); resolution = 15)            # a 3 × 3 wavelength box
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

start = 0.4 .+ 0.2 .* rand(length(design))
result = optimize_binary(problem, start; maxeval = 300)

result.value         # LDOS: how much more light the emitter gives off than in empty space
result.Q             # quality factor: how many oscillations the light survives, times 2π
result.ε             # the structure, as a plain matrix you can plot
```

`maxeval` is the budget: the number of designs tried, each costing one matrix factorization.
Next: [`examples/`](examples/README.md) has 1D, 3D, full-vector Maxwell, acoustic and mechanical
cavities.

## What it can do

| | |
|---|---|
| **Waves** | light in 1D, in 2D (either polarization) and 3D (full vector), sound, and vibrations in 2D |
| **Designs** | smallest feature size, mirror and rotation symmetry, regions held solid or empty |
| **Speed** | solves only the unknowns the design touches: about a tenth of them in 3D |
| **Limits** | an upper bound on what *any* structure in the region could reach, for scalar waves |
| **Accuracy** | every gradient is tested against finite differences; frequency and Q match [Meep](benchmark/README.md) to 0.01 % and 0.15 % |

It solves with direct sparse factorizations. That is fast and exact for sharp resonances, but
memory limits it to about 140 000 reduced unknowns in 3D, a box a few wavelengths wide. For larger
3D domains use a time-domain code such as Meep.

## How it works

1. **From variables to material.** Each design variable is a number between 0 and 1. A filter blurs
   them, which sets the feature size, and a projection pushes them toward 0 or 1
   ([`src/design/`](src/design/README.md)).
2. **From material to a score.** The *local density of states* (LDOS) says how strongly a source at a
   given point radiates. A sharp, small resonance makes it large, so maximizing the LDOS maximizes
   Q over mode volume ([`src/solve/`](src/solve/README.md)).
3. **Climb, then follow the ridge.** A high-Q resonance is so narrow that a normal optimizer keeps
   falling off it. This one first pulls a resonance onto the target frequency, then moves only in
   directions that keep it there ([`src/optimize/`](src/optimize/README.md)).
4. **Sharpen.** The design goes from gray to exactly binary in stages. Each ends when progress slows,
   never after a set number of steps.

The method in the Optics Express paper is different: it solves an eigenproblem at every step and
holds the frequency with a constraint. That code, with the scripts behind the figures, is on the
[`george-paper`](https://github.com/georg157/TopologyOptimizationHelper.jl/tree/george-paper/paper) branch.

## Results

2D, the geometry of the paper, resolution 30, 1000 factorizations: against the previous pipeline of
this package, `optimize_binary` ties with the source at the centre, gives 1.5–1.8× the LDOS
off-centre and 2.6–10× with the source outside the design, in a third to half the time (two starts
each). Tables and how to rerun them: [`benchmark/`](benchmark/README.md).

## Find your way around

```
.
├── cli.jl           every command: tests, checks, examples, benchmarks
├── src/             the package, one folder per layer
│   ├── grid/        where: the simulation box
│   ├── waves/       which wave: light, sound, vibration
│   ├── design/      what may change; ssp/ makes it binary
│   ├── solve/       how good is one structure
│   ├── optimize/    which structure is best
│   └── bounds/      how good could any be
├── docs/            the website: tutorial, recipes, method, reference
├── examples/        one short script per kind of cavity
├── test/            what is checked, and how
├── benchmark/       measured results, and the comparison with Meep
├── proofs/          what the optimizer provably does, checked in Lean
└── ext/             optional: a faster, multithreaded solver
```

Every code folder has a `README.md` that explains it, and a `CLAUDE.md` with the rules a coding agent
needs before changing it.

## Contributing

```bash
julia cli.jl test                 # tests and lint, a few minutes
julia cli.jl check                # formatting, folder rules, types
julia cli.jl example cavity_2d    # run an example
julia cli.jl docs                 # build the website
git config core.hooksPath .github/hooks    # once: check format and folder rules at each commit
```

A new objective or wave type needs a finite-difference test of its gradient
([`test/`](test/README.md)); [`src/waves/`](src/waves/README.md) shows how to add a wave type.

## Citing

Please cite the Optics Express paper; [`CITATION.bib`](CITATION.bib) has both entries.
Released under the [MIT License](LICENSE).
