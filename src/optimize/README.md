# `optimize/`: the objective and the optimizers

↑ [`src/`](../README.md)

This layer defines the quantity to maximize and the search. Both are in one folder because the search follows a
ridge that the objective defines.

## The problem

At Q = 10⁵ a detuning of 0.0005 % halves the LDOS, and nearly every change of the design shifts the resonance by
more than that. As a function of the design, the LDOS has a narrow ridge along Re ω₀ = ω, and gradient ascent is
limited to steps as short as the ridge is wide. The optimizer handles this in three ways:

1. **Smoothed objective.** The LDOS is averaged over a frequency window as wide as the resonance's distance from
   the target. Far away the window is wide and the objective smooth. On target the window is the
   resonance's own half-width.
2. **Ridge following.** Once on target, steps are tangent to the ridge, and a Newton correction removes the
   remaining detuning after each step.
3. **Gray to binary in stages**, returning to gray while that still improves the binary design.

## Example

```julia
using Uriel

ω = 2π
grid = Grid(5.0; resolution = 30)                    # 1D: a layered stack
design = DesignRegion(grid, box_mask(grid, 5.0); ε_max = 12)
problem = CavityProblem(grid, design, point_source(grid, center(grid)), ω)
result = optimize_gray(problem, fill(0.5, length(design)); maxeval = 100)
result.value, result.Q, result.return_code
```

`optimize_binary` is called the same way and needs a filtered design. Both return a `CavityResult`: the
design `p`, the material `ε`, the LDOS enhancement `value`, `Q`, the `resonance` with its field, and the
`history` of every design evaluated.

## Limitations

- **Local optima.** Different starts give different cavities. [`proofs/`](../../proofs/README.md) states what is
  guaranteed, and [`bounds/`](../bounds/README.md) computes an upper bound.
- **Direct solves.** Every design needs at least one sparse factorization. That makes sharp resonances tractable, but
  its memory limits the size of 3D problems.

## Files

| file | contents |
|---|---|
| [`Optimize.jl`](Optimize.jl) | the module, its imports and exports |
| [`problem.jl`](problem.jl) | `CavityProblem`: wave equation, design region, source and target frequency |
| [`objective.jl`](objective.jl) | `PoleObjective`: the objective, with its gradient |
| [`ridge.jl`](ridge.jl) | `retract`: back onto the target frequency |
| [`lbfgs.jl`](lbfgs.jl) | `lbfgs_box`: L-BFGS with bounds |
| [`gray.jl`](gray.jl) | `optimize_gray`: climb, then follow the ridge |
| [`binary.jl`](binary.jl) | `optimize_binary`: gray, ramp, then exactly binary |
| [`result.jl`](result.jl) | `CavityResult` |

## Method and measurements

References and assumptions are in the [Algorithms](../../docs/src/algorithms.md) page of the manual.

**Objective** ([`PoleObjective`](objective.jl)). Three solves with one factorization of A(ω)
give v = A⁻¹b, y = A⁻¹Mv, w = A⁻¹My, and from them the Padé estimate of the resonance the
source excites, ω̂₀² = ω² + vᵀMv / vᵀMy, with an exact holomorphic gradient. The objective is
log LDOS at ω + iW, W = |ω̂₀ − ω|: the LDOS averaged over a Lorentzian as wide as the pole's
distance from the target. On target it is the LDOS averaged over the mode's own half-width;
detuning lowers it smoothly. There is no eigensolve, mode tracking or frequency constraint.

W is capped at the transit half-width Γₜ = 1/(nD) (D the design region's extent, n = √Re ε_max). Before any
mode dominates, the one-pole fit can land anywhere, even in the upper half-plane. In 3D at resolution 14
the uncapped run averaged over a broad band and stalled at LDOS 3; the capped run reached 5.4 × 10³ in 1000
factorizations.

For `Maxwell3D` both use ω²(G − d) in place of G = bᵀA⁻¹b, which keeps the dipole's near field out ([`near_field`](../solve/ldos.jl)). Without it the
optimizer stalls on fine grids. A cylindrical cavity (ε = 12, 600 solves, LDOS checked at resolution 200):

| dipole | made at resolution | without, starts 1–3 | with, starts 1–3 |
|---|---:|---|---|
| along the axis | 60 | 29, 96, 98 | 4900, 6800, 950 |
| across the axis | 60 | 34, 45, 49 | 10 000, 700, 2200 |
| along the axis | 80 | 60, 135, 368 | 1500, 7200, 2900 |

On a full 3D grid (1 λ cube, ε = 6, 200 solves, starts 1–4, LDOS on the same grid) it went from 3–10 to 200–360 at resolution 16. At 12, where the near
field is weaker, there was no clear gain: better on 4 of 6 starts, much worse on 2. The Maxwell numbers below are from before.

**Climb, then ridge** ([`optimize_gray`](gray.jl)). L-BFGS ([`lbfgs_box`](lbfgs.jl))
climbs until the pole is a resonance (below) and ω is within its half-width Γ = −Im ω̂₀.
It then follows the ridge δ = Re ω̂₀ − ω = 0: every trial point is pulled back by Newton's
method on δ ([`retract`](ridge.jl), active-set steps, to within 0.1 half-width: usually one
Newton step, which costs one factorization), and the gradient is taken tangent to the ridge on the free pixels.

Where only the mass depends on the design (scalar 2D and 3D, Maxwell), the first step of a retraction uses an estimate of the pole
([`estimate.jl`](../solve/estimate.jl)): the solve projected onto the fields of the last design and corrected with its factorization. The point
reached is solved exactly. A trial point then costs one factorization instead of two. `optimize_binary` with 150 solves (80 for
Maxwell), against the same without the estimate: 2.6× LDOS in 2D (1.9–3.6), 1.6× in 3D (1.3–2.1), 24 seeds each, and 2.1× for Maxwell
(1.5–2.8, 20 seeds). Doubling the solves without the estimate gives 3.4×, 1.8× and 2.5×, so N solves do the work of about 1.7 N.

Retracting to 10⁻⁶ half-widths took about 3 factorizations per trial point and gave 1.5–4× lower LDOS at
equal factorizations (2D 8 seeds × 3 cases, 3D 3 seeds, 1D). Without retraction the iterates drift off the
ridge. At high Q the ridge is narrower than any useful step, so straight steps leave it while steps along
it stay long. The landscape along the ridge is a narrow valley (2–4 stiff concave directions, the
rest flat; measured in 2D at resolution 30), which limits the step length of L-BFGS.

**Binary designs** ([`optimize_binary`](binary.jl)). Each pass runs gray (tanh) → ramp → exactly
binary (β = ∞, subpixel-smoothed). In the ramp β doubles until the resonance survives the step to
β = ∞: pulled back onto the ridge, the binary design keeps at least half the LDOS, what a detuning
of one half-width costs. A stage ends once its second half progressed three times more slowly
than its first, but never before the stage has seen a resonance (a pole that outlives one light
transit of the design region). A binary stage gets at least as many pole solves as everything
before it. While passes improve, the next one starts from the best binary design; then the rest
of the budget goes to a binary stage.

Compared with jumping from gray to β = ∞ in every pass (ratio of the geometric-mean LDOS):

| case | pole solves | seeds | ratio |
|:---|---:|---:|---:|
| 2D, resolution 16, centered source | 300 | 70 | 1.08 |
| 2D, resolution 16, centered source | 1000 | 36 | 1.09 |
| 2D, resolution 16, off-center source | 300 | 25 | 1.25 |
| 2D, softer start (β = 4, ε = 12, resolution 10) | 200 | 60 | 2.0 |
| 2D, softer start (β = 4, ε = 12, resolution 10) | 600 | 60 | 2.8 |

In 3D (Maxwell, resolution 14, 1000 solves, 3 seeds) the LDOS is 6.0 / 7.3 / 6.2 × 10³ against
5.4 / 6.2 / 6.1 × 10³.

**Precision floor of lossless designs.** Without loss the optimizer drives Q to about
10¹⁴–10¹⁵, where Im ω₀ ≈ Re ω₀/2Q is below the round-off of the eigenvalue. Q and the LDOS at
Re ω₀ are then noise, and the LDOS can turn negative (the published code crashed in `log` here).
`PoleObjective` raises `PrecisionLimitError` on a non-positive LDOS; `optimize_gray` stops
once its steps no longer resolve the detuning (code `:STALLED`). The remedy is material loss
(complex `ε_max`).

**Spread between starts.** In 3D at 300 solves, equal but for the random start, the LDOS ranges from 9 to 360 at ε = 6 and from 900
to 22 000 at ε = 12 (resolution 16, 12 starts each). The low values are mostly unfinished runs: with 1000 solves, nine of
these starts ended at 235–345 (ε = 6, five starts) and 9000–25 500 (ε = 12, three starts), and one stayed at 48. The three weakest
went from 9 to 313, 16 to 255 and 918 to 20 800. Give 3D at least 1000 solves.

## What did not work

These variants were measured and dropped. Factors are LDOS ratios to the method above unless stated otherwise.

**Stages and projection**

- Ramping β only as far as ω stays inside the half-width, without a retraction: β advances too slowly, 0.3–0.6×.
- Ramping β by the largest step that keeps half the LDOS: still too slow, 0.6–0.9×.
- A single gray → ramp → binary pass: best at 300 solves, but it cannot leave a poor design (3D seed 2
  stuck at 1.6 × 10³).
- Binary-only stages after the first cycle: 0.6–0.9×, re-measured with the 0.1-half-width retraction.
- Resolution continuation: +13–40 % in 2D, but the choice of levels is a schedule, and it is worse in 1D.
- Moving β halfway to binary, measured by how much the material changes, instead of doubling it: 1.09× in 3D (Maxwell,
  res 14, 1000 solves, filter radius 0.15 and 0.2, 15/24 wins) and 1.08× in 2D (res 16, 300 solves, radius 0.1–0.3,
  71/144 wins), both within the noise. At radius 0.1 in 2D it is 0.88×.
- The same rule with a smoothing radius of 0.92 pixels instead of 0.55: 0.99× in 3D (14/24 wins, both versions scored at
  0.55). In 2D it raises the share of design pixels with in-between permittivity from 20–26 % to 32–43 %. An
  earlier 1.6× at filter radius 0.2, from 12 seeds, did not repeat on 12 new ones.

**L-BFGS and line search**

- The gradient of the detuning, with the curvature of a single Lorentzian, in the initial Hessian of the climb. Together with
  letting all later stages leave early once one stage had seen a resonance, 300 solves: the method without both is 1.14×
  (95 % interval 1.04–1.25) in 2D, about 1.0× in 1D, and 1.04× (0.38–2.85) in 3D (resolution 16, 14/24 wins).
- Newton–Krylov ridge steps: +20 % per factorization, slower at equal time.
- L-BFGS memory of 30–300, or of every step of the run. The latter stops short of the optimum on a quadratic with a stiffness of 10⁶.
- BB1 or geometric-mean initial scaling.
- A line-search drift predictor.
- L-BFGS memory carried across `optimize_binary` stages: better off-center, worse elsewhere. Carrying only its step
  scale: 27/48 wins, ≈ 1.0× except on the weak outside case.

**Retraction and objective**

- Correcting the ridge objective to first order for the detuning the retraction leaves, f − μδ. At low Q that remainder stalls
  the line search, in up to 60 % of the evaluations of a run, but 3D (resolution 16, 300 solves) has only 7/24 wins, and 1D and
  2D are unchanged.
- A smooth cap on the window, |e|/(1 + (|e|/Γ_t)ᵖ)^(1/p) with p = 2 or 4, in place of min(|e|, Γ_t). The minimum has a kink where
  one 3D run in 24 got stuck, but the smooth window is narrower: 0.55× and 0.69× in 3D at ε = 12, 1.0× and 1.25× at ε = 6, and
  0.7–1.35× in 2D, mostly within the noise.
- LU reuse with GMRES in the retraction: 2× slower in 2D.
- One factorization for many designs, for the final solve too and not only for the estimate of a retraction: the fields
  come from a projection onto those of earlier designs, corrected with block solves to a relative error of 10⁻⁶. It needs 3–7 times fewer factorizations for the same LDOS, but its solves take most of the
  gain back. 3D scalar with Pardiso on 4 cores: equal time at resolution 30, 11 % less at 36 (3 starts), 24 % less at 40
  (2 starts). Smaller 3D grids, 2D and Maxwell at resolution 12–16 get no faster or slower. At an error of 10⁻⁴ the
  optimizer ends at other designs.
- The pole estimate of a retraction for `TEHelmholtz`, `AcousticHelmholtz` and `Elasticity2D`, where the stiffness changes with the
  design too. It is as accurate as for the other equations and saves 10–33 % of the factorizations, but for the same time the designs
  are no better: H_z 1.12× (95 % interval 0.96–1.31, 24 starts) at resolution 20 and 1.19× (1.03–1.38, 24 starts) in 16 % more time
  at 40, sound 1.00× (0.97–1.04, 24 starts) in 2D and 0.97× (0.91–1.05, 12 starts) in 3D, elasticity 0.73× (0.13–4.2, 36 starts).
- No Newton step where the estimate already puts a trial point within 0.1 half-width: the line search gets stuck on steps of about
  10⁻¹³ in 19 of 24 starts, against 1 of 24 (scalar 3D, ε = 6, resolution 14, 300 solves). Without the estimate, retraction had the
  same flaw: over 12 starts with 1000 solves, 35 % of the evaluations left the design unchanged, now 1 %.
- Ending a line search when the objective jumps by more than the step can still gain: it frees the remaining stuck runs, but the LDOS
  is 0.98× (0.95–1.01) at 300 solves (24 starts) and 0.99× (0.99–1.00) at 1000 (12 starts).
- Chord Newton in the retraction: more factorizations per retraction, lower LDOS.
- The one-pole model G(Δ) = a + c/(Δ₀ − Δ) from the moments bᵀx, xᵀMx, xᵀMy in place of the solve at ω + iW. Its
  gradient is exact and it needs no solve, but it runs away where no pole dominates. With a moment check it is only
  ≈ 9 % faster in 2D and equal in 3D once the retraction is cheap; without the check, 0.4–1.0×.

**Discretization and solvers**

- Harmonic-mean face or edge averaging of ε. TE: the convergence drops from second to about 1.5 order on a dielectric disc.
  Maxwell: 20× worse on a sphere mode whose field is tangential. The right rule depends on the field direction:
  designs now use a tensor, see [`surface_average.jl`](../design/surface_average.jl).
- The mean of ε for every field direction in 3D, the rule before the tensor: worse than no smoothing on a sphere, see
  [benchmark/README.md](../../benchmark/README.md). With the wave-speed correction on top, Q gets worse still.
- Complex-shifted-Laplacian multigrid as a GMRES preconditioner on an optimized 2D cavity: no convergence in 1000
  iterations with 4 levels, and 880 iterations with 2 levels and the resonance deflated. Deflation is indispensable, and the
  coarse grids cannot represent the wavelength in ε = 6.
