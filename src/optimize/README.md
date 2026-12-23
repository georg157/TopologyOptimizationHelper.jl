# `optimize/` — the best structure

↑ [`src/`](../README.md)

What to maximize, and how to search for it. The two live together because the search follows a ridge
that the objective defines.

## The problem

A good cavity has a very sharp resonance, and that is exactly what makes it hard to find. At Q = 10⁵ the
LDOS drops to half if the resonance moves by 0.0005 % in frequency. Nearly every change to the design moves
it further than that. Seen from an optimizer, the landscape is a knife edge: high along the top, with a
cliff on either side. Plain gradient ascent steps off the edge and has to shrink its steps to nothing.

The approach has three parts:

1. **A smoother score.** Average the LDOS over a frequency window as wide as the resonance's distance from
   the target. Far away the window is wide and the slope gentle; on target it is the resonance's own width.
2. **Walk along the edge.** Once on target, step only in directions that keep the frequency, and correct
   any small drift after each step.
3. **Go gray to binary in stages**, and go back to gray while that still helps.

## Example

```julia
using TopologyOptimizationHelper

ω = 2π
grid = Grid(5.0; resolution = 30)                    # 1D: a stack of layers
design = DesignRegion(grid, box_mask(grid, 5.0); ε_max = 12)
problem = CavityProblem(grid, design, point_source(grid, center(grid)), ω)
result = optimize_gray(problem, fill(0.5, length(design)); maxeval = 100)
result.value, result.Q, result.return_code
```

`optimize_binary` is called the same way and needs a filtered design. Both return a `CavityResult`: the
design `p`, the material `ε`, the LDOS enhancement `value`, `Q`, the `resonance` with its field, and the
`history` of every design tried.

## Trade-offs

- **It finds a good local optimum, not the best one.** Different starts give different cavities. What is
  guaranteed, and what is not, is in [`proofs/`](../../proofs/README.md); how much room is left is what
  [`bounds/`](../bounds/README.md) estimates.
- **Each design costs a factorization.** That is what makes sharp resonances easy, and what limits the
  size of 3D problems.

## Files

| file | contents |
|---|---|
| [`Optimize.jl`](Optimize.jl) | the module: what it uses and offers |
| [`problem.jl`](problem.jl) | `CavityProblem`: wave equation, design region, source and target frequency |
| [`objective.jl`](objective.jl) | `PoleObjective`: the number to maximize, with its gradient |
| [`ridge.jl`](ridge.jl) | staying on the target frequency |
| [`lbfgs.jl`](lbfgs.jl) | `lbfgs_box`: L-BFGS with bounds and a known stiff direction |
| [`gray.jl`](gray.jl) | `optimize_gray`: climb, then follow the ridge |
| [`binary.jl`](binary.jl) | `optimize_binary`: gray, sharper, then exactly binary |
| [`result.jl`](result.jl) | `CavityResult` |

## How it works

**Objective** ([`PoleObjective`](objective.jl)). Three solves with one factorization of A(ω)
give x = A⁻¹b, y = A⁻¹Mx, w = A⁻¹My, and from them the Padé estimate of the resonance the
source excites, ω̂₀² = ω² + xᵀMx / xᵀMy, with an exact holomorphic gradient. The objective is
log LDOS at ω + iW, W = |ω̂₀ − ω|: the LDOS averaged over a Lorentzian as wide as the pole's
distance from the target. On target it is the LDOS averaged over the mode's own linewidth;
detuning lowers it smoothly. No eigensolve, mode tracking or frequency constraint. W is capped
at the transit linewidth Γₜ = 1/(nD) (D the design region's extent, n = √Re ε_max): before any
mode dominates, the one-pole fit can land anywhere, even in the upper half-plane (3D, res 14:
the uncapped run averaged over a broad band and stalled at LDOS 3; capped, 5.4 × 10³ in 1000
LUs).

**Climb, then ridge** ([`optimize_gray`](gray.jl)). L-BFGS ([`lbfgs_box`](lbfgs.jl))
climbs with the detuning gradient ∇δ, δ = Re ω̂₀ − ω, built into its initial Hessian as a
known stiff direction (curvature Γ²/(δ² + Γ²)²), until the pole is a resonance (below) and ω
is within its linewidth. It
then follows the ridge δ = 0: every trial point is pulled back by Newton's method on δ
([`retract`](ridge.jl), active-set steps, to within 0.1 linewidth: usually one
factorization), and the gradient is taken tangent to the ridge on the free pixels. Retracting
to 10⁻⁶ linewidths took about 3 factorizations per trial point and gave 1.5–4× lower LDOS at
equal LUs (2D 8 seeds × 3 cases, 3D 3 seeds, 1D); no retraction at all drifts off the ridge. At high Q the ridge is narrower than any
useful step, so straight steps fall off it while steps along it stay long. The landscape
along the ridge is a narrow valley (2–4 stiff concave directions, the rest flat; measured
2D, res 30), which sets the step lengths L-BFGS can take.

**Binary designs** ([`optimize_binary`](binary.jl)). Each pass runs gray (tanh) → ramp → exactly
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

**Precision floor of lossless designs.** Unregularized, the optimizer drives Q to about
10¹⁴–10¹⁵, where Im ω₀ ≈ Re ω₀/2Q is below the round-off of the eigenvalue. Q, the LDOS at
Re ω₀ are then noise, and the LDOS can turn negative (paper-v1 crashed in `log` here).
`PoleObjective` raises `PrecisionLimitError` on a non-positive LDOS; `optimize_gray` stops
once its steps no longer resolve the detuning (code `:STALLED`). The remedy is material loss
(complex `ε_max`).

## What did not work

Measured; don't redo without a new idea. Ramping β only as far as ω stays inside the linewidth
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
