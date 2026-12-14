# `src/` — package source

↑ [Repository root](../README.md)

| file | contents |
|---|---|
| [`TopologyOptimizationHelper.jl`](TopologyOptimizationHelper.jl) | module definition, imports, exports |
| [`grid.jl`](grid.jl) | `Grid` (1D/2D Cartesian + PML), coordinates, masks, point sources |
| [`physics.jl`](physics.jl) | `AbstractResonanceProblem` interface; PML-stretched Laplacian; `ScalarHelmholtz` |
| [`design.jl`](design.jl) | `DesignRegion`: mask-aware conic filter, tanh / sub-pixel projections, interpolation, adjoints |
| [`solve.jl`](solve.jl) | LDOS and its adjoint gradient; shift-invert resonances with fast mode tracking, eigen-sensitivities; `ShiftedSolver` (one LU serves every nearby frequency) |
| [`optimize.jl`](optimize.jl) | `CavityProblem`, `CavityEvaluator`, `optimize_cavity` (augmented Lagrangian + NLopt), successive refinement, threaded `optimize_multistart` |
| [`references.jl`](references.jl) | analytic reference designs (quarter-wave Fabry–Pérot) |

## Data flow

```
p ──W──▶ ρ̃ ──P──▶ ρ̂ ──interp──▶ ε ──▶ A(ω)=K−ω²M(ε) ──▶ LDOS, ω₀, Q
                design.jl                 physics.jl          solve.jl
◀───────────────────── design_vjp ◀──── complex gradients ◀───────┘
                                   optimize.jl orchestrates
```

## Adding a new physics

Subtype `AbstractResonanceProblem` and implement `stiffness`, `mass`, `stiffness_vjp`,
`mass_vjp` and `parameter_length` (see the docstring in `physics.jl`). Everything in
`solve.jl` and `optimize.jl` then works unchanged. The method follows Optics Express
34(5), 7629; the physics-agnostic form is what makes it transferable (acoustics, elasticity,
quantum wells; see the roadmap in the root README).
