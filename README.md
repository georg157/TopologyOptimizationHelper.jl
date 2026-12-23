# TopologyOptimizationHelper.jl

[![CI](https://github.com/georg157/TopologyOptimizationHelper.jl/actions/workflows/CI.yml/badge.svg)](https://github.com/georg157/TopologyOptimizationHelper.jl/actions/workflows/CI.yml)
[![Quality](https://github.com/georg157/TopologyOptimizationHelper.jl/actions/workflows/Quality.yml/badge.svg)](https://github.com/georg157/TopologyOptimizationHelper.jl/actions/workflows/Quality.yml)

> **Name:** this package will be renamed before registration. The working name stays until
> the new one is chosen.

Topology optimization of **resonant cavities**. It maximizes the local density of states (LDOS)
of a resonance at a target frequency, with exact adjoint gradients, density filtering and
projection, binary designs, and a physics interface that is not tied to optics.

This is the code behind

* **Eigenvalue-accelerated LDOS optimization of high-Q optical resonances**, Optics Express 34(5), 7629 (2026), arXiv:2511.16643 —
  [opg.optica.org/oe/fulltext.cfm?uri=oe-34-5-7629](https://opg.optica.org/oe/fulltext.cfm?uri=oe-34-5-7629)
* **Gearbox cavities: Ultrahigh wave confinement via broken rotational symmetry**, [arXiv:2610.42003](https://arxiv.org/abs/2610.42003)

See [`CITATION.bib`](CITATION.bib). The exact code used for the Optics Express paper is
frozen at the git tag [`paper-v1`](https://github.com/georg157/TopologyOptimizationHelper.jl/tree/paper-v1).

## The method in one paragraph

A design `p ∈ [0,1]ⁿ` is mapped (filter → projection → interpolation) to a permittivity
`ε`. The physics supplies complex-symmetric operators with `A(ω) = K − ω²M(ε)`; the LDOS of
a source `b` is `Im(bᵀA⁻¹b)`. Everything the design cannot reach (air, absorber) is
eliminated once. One factorization of what remains per step gives three solves and from them a Padé estimate ω̂₀ of the resonance the source excites, with an exact gradient. The
objective is the log LDOS at `ω + i|ω̂₀ − ω|`: the LDOS averaged over a window as wide as the
resonance's distance from the target, which pulls the resonance onto ω by itself — no
eigensolve, mode tracking or frequency constraint. A bound-constrained L-BFGS climbs until ω
lies within the resonance's linewidth, then follows the ridge Re ω̂₀ = ω, pulling every trial
point back by Newton's method. `optimize_binary` ramps from gray to exactly
binary (subpixel-smoothed) designs, each stage ending on a condition, never on a count.

The paper's method (maximize the LDOS at Re ω₀ under a frequency constraint, with an
eigensolve per step and CCSA) is on the `george-paper` branch (with bug fixes) and at tag `paper-v1` (as published).

## Quick start

```julia
using TopologyOptimizationHelper
ω = 2π                                        # λ = 1, c = 1
grid = Grid(5.0; resolution=50)                # 1D, with PML on both sides
design = DesignRegion(grid, box_mask(grid, 5.0); ε_min=1, ε_max=12)
problem = CavityProblem(grid, design, point_source(grid, center(grid)), ω)
result = optimize_gray(problem, fill(0.5, length(design)); maxeval=500)
result.value, result.Q, result.resonance.ω     # LDOS enhancement, Q, ω₀
```

2D works the same way with `Grid((Lx, Ly); ...)`; for binary designs give the design a
filter radius and call `optimize_binary`. See [`examples/`](examples/README.md).
`import Pardiso` (MKL) makes every factorization multithreaded (`ext/`). Loading the package
sets BLAS to one thread, which is fastest for its many small operations; `BLAS.set_num_threads` overrides it.

## Measured

2D paper geometry, resolution 30, 1000 factorizations, binary designs: `optimize_binary`
matches the previous pipeline with the source at the centre, and gives 1.5–1.8× the LDOS
off-centre and 2.6–10× with the source outside the design region, in a third to half the
time ([benchmark/](benchmark/README.md)). 1D (5λ, resolution 50): LDOS ≈ 1.5·10⁹ from every
random start in about 120 factorizations.

## Repository map

Every directory has a `README.md` (for people) and a `CLAUDE.md` (for coding agents),
linked in the same tree as the repository:

```
.                    README.md · CLAUDE.md
├── cli.jl           every command: tests, checks, examples
├── src/             package source, one folder per layer → src/README.md
│   ├── grid/        where: the simulation box
│   ├── waves/       which wave: light, sound, vibration
│   ├── design/      what may change; ssp/ makes it binary
│   ├── solve/       how good is one structure
│   ├── optimize/    which structure is best
│   └── bounds/      how good could any be
├── test/            test suite (gradients!)      → test/README.md
│   └── typecheck/   JET static analysis          → test/typecheck/README.md
├── examples/        runnable tutorials           → examples/README.md
├── paper/           pointer to the paper code    → paper/README.md
├── benchmark/       performance + legacy code    → benchmark/README.md
├── ext/             optional extensions (Pardiso) → ext/README.md
├── proofs/          optimizer guarantees (Lean)  → proofs/README.md
└── .github/         CI configuration             → .github/README.md
    └── workflows/                                → .github/workflows/README.md
```

## Development

```bash
julia cli.jl test                 # tests and lint
julia cli.jl check                # formatting, folder rules, types
julia cli.jl format
julia cli.jl example cavity_2d    # run an example
```

Roadmap. The goal is open-source solver software that beats commercial tools (e.g. Tidy3D) on
compute cost.

1. **Cleanup**: done.
2. **1D and 2D optimizer**: done: the pole-matched objective with ridge following
   (`optimize_gray`), scheduleless binary designs (`optimize_binary`), LDOS bounds, optional
   multithreaded factorization. Checked against Meep in the tests.
3. **3D**: scalar and full-vector (`Maxwell3D`, Yee grid) cavities with mirror symmetries,
   direct factorization (Pardiso) up to about 140 000 reduced unknowns. Open: matrix-free
   iterative solves beyond that (a stale factorization as preconditioner does not pay below
   ~150 nodes per axis: measured); the hard part is converging near sharp high-Q resonances.
4. **Headline benchmark**: the best Q/V cavity at a small fraction of Tidy3D's compute, on one
   machine.
5. **New fields**: superconducting microwave/RF resonators (Maxwell solver + a surface-loss
   objective + the 3D solver; target: beat a published qubit design that took about 340 HFSS
   runs, in tens of solves) and mechanical resonators (new elasticity solver; optimizer,
   filters and augmented Lagrangian carry over). Acoustics only as a later demo.
