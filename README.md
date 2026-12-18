# TopologyOptimizationHelper.jl

[![CI](https://github.com/georg157/TopologyOptimizationHelper.jl/actions/workflows/CI.yml/badge.svg)](https://github.com/georg157/TopologyOptimizationHelper.jl/actions/workflows/CI.yml)
[![Quality](https://github.com/georg157/TopologyOptimizationHelper.jl/actions/workflows/Quality.yml/badge.svg)](https://github.com/georg157/TopologyOptimizationHelper.jl/actions/workflows/Quality.yml)

> **Name:** this package will be renamed before registration. The working name stays until
> the new one is chosen.

Topology optimization of **resonant cavities**. It maximizes the local density of states (LDOS)
or the quality factor of a resonance while pinning the resonance's frequency. It provides
exact adjoint gradients, robust mode selection, density filtering/projection, and a physics
interface that is not tied to optics.

This is the code behind

* **Eigenvalue-accelerated LDOS optimization of high-Q optical resonances**, Optics Express 34(5), 7629 (2026), arXiv:2511.16643 —
  [opg.optica.org/oe/fulltext.cfm?uri=oe-34-5-7629](https://opg.optica.org/oe/fulltext.cfm?uri=oe-34-5-7629)
* **Gearbox cavities: Ultrahigh wave confinement via broken rotational symmetry**, [arXiv:2610.42003](https://arxiv.org/abs/2610.42003)

See [`CITATION.bib`](CITATION.bib). The exact code used for the Optics Express paper is
frozen at the git tag [`paper-v1`](https://github.com/georg157/TopologyOptimizationHelper.jl/tree/paper-v1).

## The method in one paragraph

A design `p ∈ [0,1]ⁿ` is mapped (filter → projection → interpolation) to a permittivity
`ε`. The physics supplies complex-symmetric operators with `A(ω) = K − ω²M(ε)`. The *driven*
response `A v = b` gives the LDOS `Im(b†A⁻¹b)`. The *resonances* `K u = ω₀²M u` give the
complex frequency `ω₀` and `Q = Re ω₀ / (−2 Im ω₀)`. The paper's key idea is to
maximize the LDOS **at the resonance**, `LDOS(Re ω₀(ε))`, instead of at a fixed ω. This version
keeps the target **within the resonance's linewidth**, |Re ω₀ − ω| ≤ −Im ω₀: a scale-free
constraint with no tolerance to choose, which tightens by itself as Q grows. The default
pipeline (CCSAQ, Purcell-ranked mode selection, re-broadening escapes) ends every stage on a
condition rather than an iteration count. Equality and one-sided constraints remain
available, with an augmented Lagrangian whose subproblems are solved by CCSAQ, MMA, L-BFGS or
truncated Newton.
All gradients come from one adjoint solve plus the eigenvalue sensitivity
`dλ = uᵀ(dK − λdM)u / uᵀMu`.

## Quick start

```julia
using TopologyOptimizationHelper
ω = 2π                                        # λ = 1, c = 1
grid = Grid(5.0; resolution=50)                # 1D, with PML on both sides
design = DesignRegion(grid, box_mask(grid, 5.0); ε_min=1, ε_max=12)
problem = CavityProblem(grid, design, point_source(grid, center(grid)), ω)
result = optimize_cavity(problem, fill(0.5, length(design)); maxeval=500)
result.value, result.Q, result.resonance.ω     # LDOS enhancement, Q, ω₀
```

2D works the same way with `Grid((Lx, Ly); ...)`; see [`examples/`](examples/README.md).

## What changed since `paper-v1`

| | paper-v1 | now |
|---|---|---|
| frequency constraint | inequality Re ω₀ ≥ ω (sign hack `sgn`) | ω within the linewidth (default); equality or one-sided via augmented Lagrangian |
| schedule | fixed iteration counts per stage | knob-free: stages end on conditions; re-broadening escapes |
| inner optimizers | CCSAQ | CCSAQ, MMA, L-BFGS, TNEWTON (+ SLSQP, NLopt AUGLAG) — all tested |
| cost per evaluation | 3 LU + 2 Arnoldi (≈ 60 solves); objective and constraint each re-solve | 1 LU (symbolic reuse) + ≈ 15 solves, shared by objective and constraint: **5–6× faster** ([benchmarks](benchmark/README.md)) |
| parallelism | — | thread-parallel multistart (`optimize_multistart`) |
| 2D PML | σ₀ missing a dpml² factor (4× too weak at dpml = 0.5) | fixed, tested against continuum Green's functions |
| 2D gradients | missing ∂ε/∂ρ = ε_max − ε_min (+ loss) | exact; every gradient checked by finite differences |
| filter | periodic (wraps around the design region), Zygote + FFT | sparse, mask-aware, no wrap-around, analytic adjoint |
| mode selection | nearest eigenvalue, from scratch every call | nearest or overlap-tracked, pure function of the design per subproblem |
| design region | rectangle, no symmetry | any mask (box, ball, annulus, ...), fixed solid/void regions, mirror / C2 / C4 symmetry that reduces the variables |
| high-Q behaviour | `log` of a negative LDOS crashes at Q ≈ 10¹⁴ | `:PRECISION_LIMIT` stop that returns the best design; bandwidth-averaged LDOS (complex frequency) caps Q physically |
| local optima | one start, one objective | `bandwidth_continuation` (one broad-window averaged-LDOS stage, then the constrained objective; no schedule): **≈ 1000× higher geometric-mean LDOS** with the same budget when the emitter is inside the design region. Starting designs from the bound's optimal polarization: **2.8×** for the paper's outside-source setup ([measurements](src/README.md#objectives-at-high-q-and-escaping-local-optima)) |
| how good is a design? | — | `ldos_bound`: upper bound on the (averaged) LDOS over *all* structures in the design region, by Lagrange duality |
| tests | none | 374 tests, Aqua lint, JET type analysis, formatter |

Measured old-vs-new numbers are in [`paper/`](paper/README.md).

## Repository map

Every directory has a `README.md` (for people) and a `CLAUDE.md` (for coding agents),
linked in the same tree as the repository:

```
.                    README.md · CLAUDE.md
├── src/             package source               → src/README.md
├── test/            test suite (gradients!)      → test/README.md
│   └── typecheck/   JET static analysis          → test/typecheck/README.md
├── examples/        runnable tutorials           → examples/README.md
├── paper/           reproduce the publications   → paper/README.md
├── benchmark/       performance + legacy code    → benchmark/README.md
├── ext/             optional extensions (Pardiso) → ext/README.md
└── .github/         CI configuration             → .github/README.md
    └── workflows/                                → .github/workflows/README.md
```

## Development

```bash
julia --project -e 'using Pkg; Pkg.test()'                       # tests + Aqua lint
julia --project=test/typecheck test/typecheck/jet.jl              # JET (see test/typecheck)
julia -e 'using JuliaFormatter; format(".")'                     # formatting
```

Roadmap. The goal is open-source solver software that beats commercial tools (e.g. Tidy3D) on
compute cost.

1. **Cleanup**: done.
2. **2D speed and algorithm**: done: one factorization per step shared by eigensolve and
   adjoints, linewidth constraint with a knob-free staged pipeline, Purcell-ranked mode
   selection, augmented Lagrangian for equality constraints, bandwidth continuation, LDOS bounds. Open: smoothed projection with the filter radius as the default minimum
   feature size; checks against Meep in the tests.
3. **3D solver on any CPU** (GPU later): matrix-free iterative solves instead of direct
   factorization, multithreaded, warm-started from the previous optimization step, inexact
   solves where convergence allows; mirror symmetry later. The hard part is converging near
   sharp high-Q resonances.
4. **Headline benchmark**: the best Q/V cavity at a small fraction of Tidy3D's compute, on one
   machine.
5. **New fields**: superconducting microwave/RF resonators (Maxwell solver + a surface-loss
   objective + the 3D solver; target: beat a published qubit design that took about 340 HFSS
   runs, in tens of solves) and mechanical resonators (new elasticity solver; optimizer,
   filters and augmented Lagrangian carry over). Acoustics only as a later demo.
