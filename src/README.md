# `src/` — package source

↑ [Repository root](../README.md)

| file | contents |
|---|---|
| [`TopologyOptimizationHelper.jl`](TopologyOptimizationHelper.jl) | module definition, imports, exports |
| [`grid.jl`](grid.jl) | `Grid` (1D/2D/3D Cartesian + PML), coordinates, masks (box, ball, annulus, PML), point sources |
| [`physics.jl`](physics.jl) | the `AbstractResonanceProblem` interface; the PML-stretched Laplacian in 1D/2D/3D; `ScalarHelmholtz` (E_z) |
| [`symmetry.jl`](symmetry.jl) | `SymmetryReduced`, the exact restriction of any physics to symmetric fields (used automatically), and `Restricted`, a problem on part of its unknowns |
| [`scalar_wave.jl`](scalar_wave.jl) | scalar waves with the design in the stiffness, in 1D/2D/3D: `TEHelmholtz` (H_z), `AcousticHelmholtz`, and `ScalarWave` behind both |
| [`design.jl`](design.jl) | `DesignRegion`: symmetry reduction (mirror / C2 / C4), fixed solid/void regions, mask-aware conic filter, tanh / sub-pixel projections, interpolation, adjoints |
| [`solve.jl`](solve.jl) | LDOS (also bandwidth-averaged, at a complex frequency) and its adjoint gradient; the Padé source pole ω̂₀ and its holomorphic gradient; the resonance nearest a frequency (shift-invert Arnoldi, for reporting); pluggable sparse factorization (`set_linear_solver!`) |
| [`condense.jl`](condense.jl) | `Condensed`: the problem on the unknowns the design touches, with the fixed exterior eliminated once and interpolated between ω and ω + iΓt; every objective runs on it |
| [`evaluator.jl`](evaluator.jl) | `CavityProblem`; `PoleObjective`, the pole-matched LDOS objective (no eigensolve), its ridge tangent and `retract` onto the ridge Re ω̂₀ = ω; `PrecisionLimitError` |
| [`algorithms.jl`](algorithms.jl) | `lbfgs_box`: bound-constrained L-BFGS with a known stiff direction, strong-Wolfe line search, optional retraction |
| [`pipeline.jl`](pipeline.jl) | `optimize_gray` (climb, then follow the ridge), `optimize_binary` (cyclic gray/binary stages), `CavityResult`, the stage-leaving rule |
| [`elasticity.jl`](elasticity.jl) | `Elasticity2D`: plane-stress mechanical resonators (Q1 elements, lumped mass, complex-coordinate PML), `point_force` |
| [`maxwell.jl`](maxwell.jl) | `Maxwell3D`: full-vector 3D Maxwell on a Yee grid (E on edges, PML as uniaxial material tensors, so K and M stay complex symmetric), `dipole_source` |
| [`bounds.jl`](bounds.jl) | `ldos_bound`: upper bound on the (bandwidth-averaged) LDOS by the Lagrange dual of the power-conservation relaxation (Newton on the multipliers), and a starting design from its optimal polarization; for symmetry-reduced problems optionally on the symmetry orbits (symmetric designs; 3D) |
| [`references.jl`](references.jl) | analytic reference designs (quarter-wave Fabry–Pérot) |

## Data flow

```
p ──S──▶ x ──W──▶ ρ̃ ──P──▶ ρ̂ ──interp──▶ ε ──▶ A(ω)=K−ω²M(ε) ──▶ LDOS, ω₀, Q
                design.jl                 physics.jl          solve.jl
◀───────────────────── design_vjp ◀──── complex gradients ◀───────┘
              evaluator.jl evaluates · algorithms.jl steps · pipeline.jl orchestrates
```

## Adding a new physics

Subtype `AbstractResonanceProblem` and implement `stiffness`, `mass`, `stiffness_vjp`,
`mass_vjp` and `parameter_length` (see the docstring in `physics.jl`). Everything in
`solve.jl`, `evaluator.jl` and the optimizers then works unchanged. The method follows Optics Express
34(5), 7629; the physics-agnostic form is what makes it transferable (acoustics, elasticity,
quantum wells; see the roadmap in the root README).

## Exploiting structure: symmetry reduction

When the design region, the background and the source are symmetric (mirror x/y/z, C2, C4),
`CavityProblem` solves on the symmetric fields only: `PᵀKP − ω² diag(Pᵀε)`, with `P` the
orbit-copy matrix (signed for vector fields; for TE, acoustics and elasticity, K(ε) is
reduced the same way). This is exact for the LDOS of the source and for every mode the source can
excite. It is again complex symmetric with a diagonal mass matrix, so nothing downstream
changes. Measured on the 2D emitter (C2v, 75 × 75 nodes): 5625 → 1444 unknowns, an evaluation
takes 11 ms instead of 40 ms, and a 300-evaluation run 3.1 s instead of 14 s. It also removes
the modes of the other symmetry classes. On the full grid, the eigenvalue nearest ω is
sometimes such a mode: the source cannot excite it, and its LDOS gradient is exactly zero.

A point source between nodes is shared among its neighbouring nodes (multilinear weights), so
a centred source stays symmetric on any grid. In 3D, three mirrors solve on 1/8 of the grid
(res 20 cube: 140 608 → 17 576 unknowns). `CavityProblem` reports when it falls back to the
full grid.

## Exploiting structure: condensation

Only the design changes between evaluations. [`condense(problem)`](condense.jl) eliminates
every other unknown (air, PML) once: with λ = ω², `A(λ)x = b` becomes
`(A_II(λ) − Σ(λ))x = b` on the unknowns the design touches, where
`Σ(λ) = A_IE A_EE(λ)⁻¹ A_EI` never changes. Every objective
runs on this system with one factorization per evaluation, at ω: it gives the three fields
behind the pole, and the field v at ω + iW for the LDOS is sought in their span. The correction
d = F⁻¹(b − A(ω + iW)v) measures what is missing; it joins the span until ‖d‖ ≤ √eps ‖v‖ (one or
two solves). The LDOS error is second order in the field error, because A = Aᵀ and the projection
is Galerkin, so it is then at round-off: whether an evaluation takes one factorization or two
changes its cost, not its result. Two are taken when the measured convergence rate says that the
corrections would not get there in 8 directions (a wide window: 5–20 % of evaluations). The optimizers do the set-up themselves; call
`condense(problem)` to share it between runs. The reported LDOS, resonance and Q come from the
full problem. An exterior with a sharp resonance of its own near ω is not eliminated (a
warning says so). Measured time per evaluation (3D: cube, three mirrors, Pardiso on 4 threads; 2D:
two mirrors, UMFPACK). LDOS and gradient agree with the full problem to 1e-7 or better:

| | unknowns | set-up | random design | finished design |
|---|---|---|---|---|
| 2D, res 40 | 6 400 → 1 600 | 0.3 s | 40 → 11 ms | |
| 3D, res 10 | 10 350 → 1 078 | 6 s | 0.15 → 0.019 s | |
| 3D, res 14 | 28 224 → 3 100 | 6–10 s | 0.74 → 0.15 s | 0.43 → 0.09 s |
| 3D, res 20 | 81 900 → 8 428 | 35 s | 3.5 → 0.81 s | 2.7 → 0.47 s |

A random design has a wide window and needs the second factorization; a finished one does not.

## The optimizer

**Objective** ([`PoleObjective`](evaluator.jl)). Three solves with one factorization of A(ω)
give x = A⁻¹b, y = A⁻¹Mx, w = A⁻¹My, and from them the Padé estimate of the resonance the
source excites, ω̂₀² = ω² + xᵀMx / xᵀMy, with an exact holomorphic gradient. The objective is
log LDOS at ω + iW, W = |ω̂₀ − ω|: the LDOS averaged over a Lorentzian as wide as the pole's
distance from the target. On target it is the LDOS averaged over the mode's own linewidth;
detuning lowers it smoothly. No eigensolve, mode tracking or frequency constraint. W is capped
at the transit linewidth Γₜ = 1/(nD) (D the design region's extent, n = √Re ε_max): before any
mode dominates, the one-pole fit can land anywhere, even in the upper half-plane (3D, res 14:
the uncapped run averaged over a broad band and stalled at LDOS 3; capped, 5.4 × 10³ in 1000
LUs).

**Climb, then ridge** ([`optimize_gray`](pipeline.jl)). L-BFGS ([`lbfgs_box`](algorithms.jl))
climbs with the detuning gradient ∇δ, δ = Re ω̂₀ − ω, built into its initial Hessian as a
known stiff direction (curvature Γ²/(δ² + Γ²)²), until the pole is a resonance (below) and ω
is within its linewidth. It
then follows the ridge δ = 0: every trial point is pulled back by Newton's method on δ
([`retract`](evaluator.jl), active-set steps, to within 0.1 linewidth: usually one
factorization), and the gradient is taken tangent to the ridge on the free pixels. Retracting
to 10⁻⁶ linewidths took about 3 factorizations per trial point and gave 1.5–4× lower LDOS at
equal LUs (2D 8 seeds × 3 cases, 3D 3 seeds, 1D); no retraction at all drifts off the ridge. At high Q the ridge is narrower than any
useful step, so straight steps fall off it while steps along it stay long. The landscape
along the ridge is a narrow valley (2–4 stiff concave directions, the rest flat; measured
2D, res 30), which sets the step lengths L-BFGS can take.

**Binary designs** ([`optimize_binary`](pipeline.jl)). Each pass runs gray (tanh) → ramp → exactly
binary (β = ∞, subpixel-smoothed). In the ramp β doubles until the resonance survives the step to
β = ∞: pulled back onto the ridge, the binary design keeps at least half the LDOS, what a detuning
of one linewidth costs. A stage leaves once its second half progressed three times more slowly
than its first, but none before the run has found a resonance (a pole that outlives one light
transit of the design region), and a binary stage gets at least as many pole solves as everything
before it. While passes improve, the next one starts from the best binary design; then the rest
of the budget goes to a binary stage. Against jumping from gray to β = ∞ in every pass (2D, res
16, LDOS geometric mean): centred 1.08× at 300 pole solves (70 seeds) and 1.09× at 1000 (36),
off-centre 1.25× at 300 (25); from a softer start (β = 4, ε = 12, res 10) 2.0× at 200 and 2.8× at
600 (60 seeds). In 3D (Maxwell, res 14, 1000 solves, 3 seeds) 6.0 / 7.3 / 6.2 × 10³
against 5.4 / 6.2 / 6.1 × 10³.

**Measured negative** (don't redo without a new idea): ramping β only as far as ω stays inside the linewidth
without a retraction (β crawls: 0.3–0.6×), or by the largest step that keeps half the LDOS (still
crawls: 0.6–0.9×); a single gray → ramp → binary pass (best at 300 solves, but it locks in: 3D
seed 2 stuck at 1.6 × 10³); Newton–Krylov ridge steps (+20 % per
factorization, slower at equal time); L-BFGS memory 30–300; BB1 or geometric-mean initial
scaling; a line-search drift predictor; LU reuse with GMRES in the retraction (2× slower in
2D); chord Newton in the retraction (more factorizations per retraction, lower LDOS);
resolution continuation (+13–40 % in 2D but the level choice is a schedule; worse in 1D);
L-BFGS memory carried across `optimize_binary` stages (better off-centre, worse elsewhere),
or only its step scale (27/48 wins, ≈ 1.0× except on the weak outside case); binary-only
stages after the first cycle (re-measured with the 0.1-linewidth retraction: 0.6–0.9×);
the one-pole model G(Δ) = a + c/(Δ₀ − Δ) from the moments bᵀx, xᵀMx, xᵀMy in place of the
solve at ω + iW (exact gradient, no solve; it runs away where no pole dominates, and with a
moment check it is only ≈ 9 % faster in 2D and equal in 3D once the retraction is cheap;
without the check, 0.4–1.0× once the retraction is cheap); harmonic-mean face/edge averaging of
ε (TE: second → ~1.5 order on a dielectric disc; Maxwell: 20× worse on a sphere mode whose
field is tangential: the right rule depends on the field direction, so only anisotropic
averaging can win); complex-shifted-Laplacian multigrid as a GMRES preconditioner on an
optimized 2D cavity (no convergence in 1000 iterations with 4 levels; 880 with 2 levels and
the resonance deflated; deflation is indispensable, the coarse grids cannot represent the
wavelength in ε = 6).

**Upper bounds** ([`ldos_bound`](bounds.jl)). These bound the LDOS that *any* structure in the
design region can reach, by the Lagrange dual of the problem relaxed to power-conservation
constraints over clusters of design nodes (Kuang & Miller, PRL 125, 263607 (2020); Chao et al.,
Rep. Prog. Phys. 85, 126401 (2022)). Any feasible dual point is a valid bound, and the dual is
minimized by Newton's method from a closed-form feasible start; with several clusters the
minimum lies on the boundary of the feasible set, so an interior-point (log-det barrier)
method takes over. A 3λ × 3λ region (2025 nodes)
takes about 10 s. The averaged LDOS is bounded for every Q_bw; the single-frequency LDOS is
bounded only with material loss. Measured on the problems above, with Q_bw = 10 / 10² / 10³ / 10⁴:

| problem | bound (1 cluster) | achieved |
|---|---|---|
| source at the centre | 15 / 153 / 1.5e3 / 1.5e4 (= 1.53 Q_bw) | LDOS ≈ 1.0 Q (designs at 65–90 % of the per-Q limit) |
| source outside | 1.8 / 4.2 / 17 / 88 (lossy: ≤ 955 at a single frequency) | 50 at Q ≈ 1.5e4 |

16 clusters tighten these by about 1 %. The table explains the outside case. A broad window
can gain at most about 2 there, so the broad stage optimizes a near-field reflector rather than
a resonator, and continuation cannot help. The room left is at high Q, up to the
single-frequency bound.

**How tight is it?** It depends on the regime (2D TM, source at the centre, resolution 16–30).

*Bandwidth-averaged LDOS, the regime of Chao et al.: near-tight.* Designs optimized directly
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

**Starting from the bound** (`ldos_bound(problem).info.design`). The dual's optimal
polarization p* defines a relaxed permittivity on each node, ρ = Re(p*/u)/Δ, clamped to
[0, 1]. With the earlier `optimize_cavity` pipeline (branch `george-paper`) a run from it beat
random starts for the outside source (LDOS 103 against a best of 50). With `optimize_binary`
it does not (2D, resolution 20, 1000 factorizations, single-frequency bound):

| case | 6 random starts | bound design (1 / 3 clusters) | 0.4 + 0.2·bound design (+ noise, 5 runs) | bound |
|---|---|---|---|---|
| centre | 5.3e4 – 6.5e4 | 1.6e3 / 2.9e4 | 4.1e4 – 9.4e4 (median 6.8e4) | 1.2e6 |
| off-centre | 2.6e4 – 4.5e4 | 5.4e2 / 8.4e3 | 1.1e3 – 3.7e4 | 1.0e6 |
| outside | 8 – 245 (median 174) | 182 / 10 | 27 – 162 | 7.4e2 |

Why: the dual's optimum is not a structure. A structure needs χ = p*/(Δu) real and in [0, 1]
on every node; over 1–8 clusters about half of |p*|² (49–58%) sits where Re χ lies outside
[0, 1] (permittivities below ε_min or above ε_max), while Im χ is near 0. Clamping that to a
design destroys the field: the seed itself has LDOS 0.3–3 (the bound is 10⁶) and its nearest
mode has Q ≈ 30. It is not a cavity, and as a near-binary start it also stalls the gray climb
(blended toward 0.5 it is on par with random starts at the centre and worse elsewhere). The
same unphysical polarization is what makes the bound loose. The best random-start designs reach about 5% of the bound (air-core starts about 20%) with
the source in the design region and a third of it with the source outside.
Use `ldos_bound` to see how much room is left.

**Precision floor of lossless designs.** Unregularized, the optimizer drives Q to about
10¹⁴–10¹⁵, where Im ω₀ ≈ Re ω₀/2Q is below the round-off of the eigenvalue. Q, the LDOS at
Re ω₀ are then noise, and the LDOS can turn negative (paper-v1 crashed in `log` here).
`PoleObjective` raises `PrecisionLimitError` on a non-positive LDOS; `optimize_gray` stops
once its steps no longer resolve the detuning (code `:STALLED`). The remedy is material loss
(complex `ε_max`).

