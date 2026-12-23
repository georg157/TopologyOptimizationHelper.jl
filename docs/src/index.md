# TopologyOptimizationHelper.jl

**TopologyOptimizationHelper.jl** is a free and open-source Julia package for density-based topology
optimization of resonant cavities. It maximizes the local density of states (LDOS) at a point, at a
prescribed frequency, over the material distribution in a design region, for Maxwell's equations and
for scalar, acoustic and elastic waves in the frequency domain.

![An optimized cavity and the field it traps](assets/cavity.png)

*Left: permittivity of a 2D cavity (``E_z`` polarization) optimized from a random start, 3 × 3 wavelengths,
with ``ε = 1`` or ``6`` except in
subpixel-smoothed interface pixels. Right: the field of a point source at its centre.*

## Features

- **Wave equations**: scalar Helmholtz (1D; ``E_z`` in 2D; scalar waves in 3D), ``H_z`` in 2D, full-vector
  Maxwell on a Yee grid in 3D, pressure acoustics, and plane-stress elasticity in 2D. All have
  [perfectly matched layers](introduction.md#Discretization-and-boundaries).
- **[Pole-matched objective](algorithms.md#Pole-matched-objective)**: the resonance is estimated from the factorization that
  the LDOS needs anyway, without an eigensolve or a frequency constraint.
- **[Ridge-following optimizer](algorithms.md#optimize_gray)** for high-``Q`` designs, whose linewidth is much smaller
  than the frequency shift caused by a typical design update.
- **[Binary designs](algorithms.md#optimize_binary)**, up to interface pixels, through subpixel-smoothed projection at
  ``β = ∞``, with no ``β`` schedule to choose.
- **Fabrication constraints**: a conic filter for the length scale, mirror, ``C_2`` and ``C_4`` symmetry, and fixed
  solid or void regions.
- **[Reduced systems](algorithms.md#Condensation)**: symmetry reduction, and elimination of every unknown the
  design does not touch, which leaves about a tenth of them in 3D.
- **[Upper bounds](algorithms.md#ldos_bound)** on the LDOS of any structure in the design region, for the scalar
  Helmholtz equation.
- **Validation**: gradients are tested against finite differences, and the frequency and ``Q`` of a ring resonator
  agree with [Meep](https://meep.readthedocs.io) to 0.01 % and 0.15 %
  ([table](https://github.com/georg157/TopologyOptimizationHelper.jl/tree/main/benchmark#independent-check-meep)).

The solvers are direct sparse factorizations, whose memory limits 3D problems to about 140 000 reduced
unknowns, a domain a few wavelengths wide. See [Scope](introduction.md#Scope-and-limitations) for when a
time-domain code is the better choice.

## Installation

Julia 1.10 or newer is required.

```julia
using Pkg
Pkg.add(url = "https://github.com/georg157/TopologyOptimizationHelper.jl")
```

MKL Pardiso is an optional multithreaded solver; see [Linear solvers](algorithms.md#Linear-solvers).

## Documentation

- [Introduction](introduction.md): the equations solved, the discretization, units and scope.
- [Algorithms](algorithms.md): each method with its references, assumptions and failure modes.
- Tutorials: [a 2D cavity](tutorials/cavity.md) from start to finish, and [common tasks](tutorials/tasks.md).
- Reference: the [exported functions](reference.md) and the [internal ones](internals.md).

The source code and the issue tracker are on
[GitHub](https://github.com/georg157/TopologyOptimizationHelper.jl).

## Citing

If the package contributes to a publication, please cite G. Shaker *et al.*, *Optics Express* **34**(5), 7629
(2026). [Citing](citing.md) has the BibTeX entries and the references for individual algorithms.

The package is released under the
[MIT License](https://github.com/georg157/TopologyOptimizationHelper.jl/blob/main/LICENSE).
