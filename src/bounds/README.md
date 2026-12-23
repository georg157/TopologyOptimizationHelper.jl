# `bounds/`: upper bounds on the LDOS

↑ [`src/`](../README.md)

This layer computes a number that the LDOS of **no** structure in the design region, made of the given materials, can
exceed. A design close to it is close to globally optimal. For a design far below it, either better designs exist
or the bound is loose.

The polarization currents in any structure conserve power. Maximizing the LDOS over all currents that satisfy only this
condition is a relaxation of the design problem, and its Lagrange dual is a convex problem whose value bounds the LDOS of
every structure.

## Example

```julia
using TopologyOptimizationHelper

ω = 2π
grid = Grid((2.0, 2.0); resolution = 10)
design = DesignRegion(grid, box_mask(grid, (1.0, 1.0)); ε_max = 6 + 1e-2im)
problem = CavityProblem(grid, design, point_source(grid, center(grid)), ω)
limit, info = ldos_bound(problem)                       # at a single frequency
limit100, _ = ldos_bound(problem; q_bandwidth = 100)    # averaged over a bandwidth ω/100
```

## Limitations

- **Lossless materials have no bound at a single frequency:** Q is unbounded, so the result is `Inf`.
  Give `ε_max` some loss, or a finite `q_bandwidth`.
- **Only for `ScalarHelmholtz`.** It needs a dense matrix over the design's nodes, so it suits a few
  thousand of them.
- **Symmetry.** The bound holds for any design by default. If the problem is symmetry-reduced, `symmetric = true`
  bounds only the designs with that symmetry, at much lower cost.
- **`clusters`** imposes power conservation on each block of the region separately, which is tighter but slower.
- The bound is not necessarily attainable. The measurements below give the gaps.

## Files

| file | contents |
|---|---|
| [`Bounds.jl`](Bounds.jl) | the module, its imports and exports |
| [`bound.jl`](bound.jl) | `ldos_bound` |
| [`dual.jl`](dual.jl) | the convex problem behind it and its minimization |

## Method and results

**Upper bounds** ([`ldos_bound`](bound.jl)). These bound the LDOS that *any* structure in the
design region can reach, by the Lagrange dual of the problem relaxed to power-conservation
constraints over clusters of design nodes (Kuang & Miller, PRL 125, 263607 (2020); Chao et al.,
[Nat. Rev. Phys. 4, 543 (2022)](https://doi.org/10.1038/s42254-022-00468-w)). Any feasible dual point is a valid bound, and the dual is
minimized by Newton's method from a closed-form feasible start; with several clusters the
minimum lies on the boundary of the feasible set, so an interior-point (log-det barrier)
method takes over. A 3λ × 3λ region (2025 nodes)
takes about 10 s. The averaged LDOS is bounded for every Q_bw; the single-frequency LDOS is
bounded only with material loss. Measured on the 2D geometry of the
Optics Express paper (4λ × 4λ, 3λ × 3λ design region), with Q_bw = 10 / 10² / 10³ / 10⁴:

| problem | bound (1 cluster) | achieved |
|---|---|---|
| source at the centre | 15 / 153 / 1.5e3 / 1.5e4 (= 1.53 Q_bw) | LDOS ≈ 1.0 Q (designs at 65–90 % of the per-Q limit) |
| source outside | 1.8 / 4.2 / 17 / 88 (lossy: ≤ 955 at a single frequency) | 50 at Q ≈ 1.5e4 |

16 clusters tighten these by about 1 %. With the source outside, a broad window can gain at most
about 2, so a broad stage optimizes a near-field reflector and not a resonator, and continuation in the
window does not help. The remaining room is at high Q, up to the single-frequency bound.

**Tightness** depends on the regime (2D TM, source at the centre, resolution 16–30).

*Bandwidth-averaged LDOS: nearly tight, as in Chao et al.,
[Nanophotonics 12, 549 (2023)](https://doi.org/10.1515/nanoph-2022-0600).* Designs optimized directly
for `averaged_ldos` (L-BFGS, 2–3 random starts) against the bound with 8 clusters:

| q_bandwidth | 10 – 10³ | 10⁴ | 10⁵ | ∞ (single frequency) |
|---|---|---|---|---|
| lossless | 1.6–1.7× | 1.8× | 1.9× | bound infinite |
| ε = 6 + 10⁻⁴i (Q_mat = 6×10⁴) | – | 1.8× | 3.2× | 5× (12× from random starts) |

Equality constraints (valid for binary designs) give the same bound: the multipliers stay
positive.

*Single frequency with material loss: the gap was mostly the optimizer.* From random starts
the designs reach LDOS ≈ 6×10⁴ with Q ≈ 1.1–1.4× Q_mat, for every loss over three decades.
They are *dielectric modes*: 70–90% of the field energy sits in the lossy material (f), so
Q_abs ≈ Q_mat/f is capped. The bound only charges absorption inside material, and it allows
about 12× more (7.2×10⁵ with 8 clusters or one constraint per pixel, at resolution 12; it is
resolution-independent). *Air modes* close half of that gap. Seeding with a circular Bragg
grating around an air core (core radius 2.405/2π, the first zero of J₀, then quarter-wave
rings; clamped to [0.1, 0.9]) gives f ≈ 0.22–0.25, Q ≈ 2.2–2.5×10⁵ and

| start | LDOS at res 20 | refined at res 30 |
|---|---|---|
| random | 5.5×10⁴ | 5.9×10⁴ |
| dielectric core (same grating) | 2.3×10⁴ | – |
| air core: 4 rings / with noise ±0.2 (4 seeds) | 1.1×10⁵ / 0.7–1.4×10⁵ | 1.4×10⁵ / 1.3×10⁵ |

The two families are separate basins, and the optimizer never crosses between them. The
basin is robust to ±50% ring-width changes and to noise, but not to doubling the dielectric
width, to fewer than 4 rings, or to a core radius of 0.42. Run directly at resolution 30, the
air seed stalls at 2×10⁴, with Q limited by radiation. Starting at 20 and refining at 30
does not stall. The remaining 5× is open: the duality gap of the nonconvex QCQP, or further
basins.

**Starting from the bound** (`info.design` in the example above). The dual's optimal
polarization p* defines a relaxed permittivity on each node, ρ = Re(p*/u)/Δ, clamped to
[0, 1]. With the earlier `optimize_cavity` pipeline (branch `george-paper`) a run from it beat
random starts for the outside source (LDOS 103 against a best of 50). With `optimize_binary`
it does not (2D, resolution 20, 1000 factorizations, single-frequency bound):

| case | 6 random starts | bound design (1 / 3 clusters) | 0.4 + 0.2·bound design (+ noise, 5 runs) | bound |
|---|---|---|---|---|
| centre | 5.3e4 – 6.5e4 | 1.6e3 / 2.9e4 | 4.1e4 – 9.4e4 (median 6.8e4) | 1.2e6 |
| off-centre | 2.6e4 – 4.5e4 | 5.4e2 / 8.4e3 | 1.1e3 – 3.7e4 | 1.0e6 |
| outside | 8 – 245 (median 174) | 182 / 10 | 27 – 162 | 7.4e2 |

The reason is that the dual's optimum is not a structure. A structure needs χ = p*/(Δu) real and in [0, 1]
on every node; over 1–8 clusters about half of |p*|² (49–58%) sits where Re χ lies outside
[0, 1] (permittivities below ε_min or above ε_max), while Im χ is near 0. After clamping, the field is
no longer the same: the seed itself has LDOS 0.3–3 (the bound is 10⁶) and its nearest
mode has Q ≈ 30. It is not a cavity, and as a near-binary start it also stalls the gray climb
(blended toward 0.5 it is on par with random starts at the centre and worse elsewhere). The
same unphysical polarization is what makes the bound loose. The best random-start designs reach about 5% of the bound (air-core starts about 20%) with
the source in the design region and a third of it with the source outside.
Use `ldos_bound` to see how much room is left.
