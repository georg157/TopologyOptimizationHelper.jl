# Algorithms

This page describes each method in the package: what it computes, what it assumes, when it fails, and the work to cite for it. The
notation is that of the [Introduction](introduction.md). Cost is counted in factorizations of the system matrix, which dominate
the run time.

| task | function | method |
|:---|:---|:---|
| optimize a binary design | [`optimize_binary`](@ref) | [gray, ramp and binary stages](#optimize_binary) |
| optimize a gray design | [`optimize_gray`](@ref) | [climb, then ridge following](#optimize_gray) |
| find a resonance and its ``Q`` | [`resonance`](@ref) | [shift-invert Arnoldi](#Resonances) |
| bound the LDOS of any design | [`ldos_bound`](@ref) | [Lagrange duality](#ldos_bound) |

For most designs, use `optimize_binary` with a [`TanhProjection`](@ref) of ``β = 8``, a physical `filter_radius`, and a small
material loss. Use `optimize_gray` for studies of the unconstrained problem, or in 1D without a filter.

# Optimizers

## `optimize_gray`

Below, ``Γ = -\operatorname{Im} \hat ω_0`` is the half-width of the resonance, and *linewidth* means ``Γ``.

[`optimize_gray`](@ref) maximizes the [pole-matched objective](#Pole-matched-objective) over ``p ∈ [0,1]^n`` at a fixed projection, in two
phases.

1. **Climb.** [Bound-constrained L-BFGS](#Bound-constrained-L-BFGS) runs until the source excites a resonance, meaning a pole narrower than the
   transit linewidth ``Γ_t``, and the target lies within its linewidth, ``|\operatorname{Re} \hat ω_0 - ω| ≤ Γ``.
2. **Ridge.** Each trial point is [retracted](#Retraction) onto ``\operatorname{Re} \hat ω_0 = ω``, and the gradient is projected onto the tangent of
   that surface. This is Riemannian L-BFGS with transport by projection [1].

At high ``Q`` the ridge is narrower than any useful step, so a straight step leaves it, while steps along it can remain long.

- **Assumes** a single dominant resonance near ``ω`` once the climb ends.
- **Cost**: `maxeval` counts pole solves, each one factorization: one per design evaluated, plus the Newton steps of the retraction. The second
  factorization that a [wide window](#Pole-matched-objective) needs is not counted. In a 2D run with `maxeval = 300`, 166 designs were
  evaluated with 332 factorizations.
- **Fails** when the material is lossless and ``Q`` reaches about ``10^{14}``–``10^{15}``: ``\operatorname{Im} ω_0`` is then below round-off, and the LDOS is
  noise. The run stops with `:STALLED`. Give `ε_max` a positive imaginary part.
- **Returns** a local optimum. Along the ridge the landscape is a valley with 2–4 stiff concave directions (2D, resolution 30),
  which limits the step length.

## `optimize_binary`

[`optimize_binary`](@ref) repeats passes of three stages, each a run of the gray optimizer:

1. **Gray**, at the problem's own ``β``.
2. **Ramp**: ``β`` doubles until the design survives the step to ``β = ∞``, meaning that the binary design, retracted onto the ridge, keeps at
   least half the LDOS. A detuning of one linewidth costs the same factor.
3. **Binary**: ``β = ∞`` with [subpixel smoothing](#Subpixel-smoothed-projection), for at least as many evaluations as everything before it.

A stage ends when ``\log \mathrm{LDOS}`` gained three times more slowly per evaluation in its second half than in its first, but never
before the run has found a resonance. While passes improve, the next one starts from the best binary design. The rest of the budget
then goes to a binary stage.

- **Assumes** a filtered design. Without a filter the ``β = ∞`` map has no gradient, and the function throws an error.
- **Cost**: `maxeval` counts pole solves over all stages, as in `optimize_gray`.
- **Fails** when the budget ends before a resonance has formed. The result then has a low ``Q`` and may be off target; check
  `result.constraint`, the relative detuning, and increase `maxeval` or change the start.
- **Depends on the start.** With the source outside the design region, two starts gave LDOS 168 and 268 (2D, resolution 30, 1000
  factorizations).

Measured against jumping from gray to ``β = ∞`` in every pass, as the ratio of geometric-mean LDOS:

| case (2D, resolution 16) | evaluations | seeds | ratio |
|:---|---:|---:|---:|
| source at the centre | 300 | 70 | 1.08 |
| source at the centre | 1000 | 36 | 1.09 |
| source off-centre | 300 | 25 | 1.25 |

Full results, including the comparison with the earlier CCSA pipeline and 3D runs, are in
[`benchmark/`](https://github.com/georg157/TopologyOptimizationHelper.jl/tree/main/benchmark).

## Convergence guarantees

Three properties are proven in Lean 4 for a model of the algorithm
([statements and proofs](https://github.com/georg157/TopologyOptimizationHelper.jl/tree/main/proofs)):

- every run terminates, after at most as many stages as the budget has pole solves;
- no accepted iterate repeats within one run of L-BFGS (the climb or the ridge of a stage), and the successive best binary designs are
  distinct;
- if the objective is bounded above, only finitely many steps gain ``ε`` or more, for any ``ε > 0``.

Convergence of the gradient to zero follows from Zoutendijk's theorem [2] only where the gradient is Lipschitz, which fails where the
dominant pole switches from one mode to another. The global maximum is not guaranteed.

# Components of the optimizers

## Pole-matched objective

Let ``x = A^{-1}b``, ``y = A^{-1}Mx``, with ``A = A(ω)``. The resonance that the source excites is estimated by

```math
\hat ω_0^2 = ω^2 + \frac{x^T M x}{x^T M y} .
```

With ``G(λ) = b^T A^{-1} b`` and ``λ = ω^2``, the correction is ``2G'/G''``, the pole of the model ``G ≈ a + c/(λ_0 - λ)``. This is the ``[1/1]``
Padé approximant of ``G``, the lowest order of the Padé-via-Lanczos approach to transfer functions [3]. A third solve, ``w = A^{-1}My``, gives its
derivative with respect to ``ε``. The objective is the LDOS at a complex frequency,

```math
f(p) = \log \operatorname{Im}\left(b^† A(ω + iW)^{-1} b\right), \qquad W = \min\left(|\hat ω_0 - ω|,\, Γ_t\right), \qquad Γ_t = \frac{1}{nD},
```

which equals the LDOS averaged over a Lorentzian of half-width ``W`` [4]. Far from the target the window is wide and the objective smooth. On
target, ``W`` is the half-width of the resonance. ``D`` is the largest extent of the design region and ``n = \sqrt{\operatorname{Re} ε_{\max}}``, so ``Γ_t`` is the
linewidth of a mode that survives for one transit of light.

- **Implementation**: [`PoleObjective`](@ref TopologyOptimizationHelper.Optimize.PoleObjective) and
  [`source_pole`](@ref TopologyOptimizationHelper.Solve.source_pole).
- **Assumes** that ``A`` is linear in ``ω^2`` (nondispersive materials and a PML at fixed frequency), up to the correction for
  [condensed](#Condensation) systems.
- **Exact** for one resonance on a background that is constant in ``λ``.
- **Cost**: one factorization and three solves; a second factorization is needed in 5–20 % of evaluations, when the window is wide.
- **Fails** when no mode dominates, for example at a random start: the estimate can then lie anywhere, including the upper half-plane.
  The cap ``Γ_t`` handles this case. Without it, a 3D run at resolution 14 stalled at LDOS 3; with it, the run reached 5.4 × 10³ in 1000
  factorizations.

## Bandwidth-averaged LDOS

Averaging the LDOS over a Lorentzian of half-width ``Γ_w = ω/2Q_\mathrm{bw}`` is equivalent to one solve at a complex frequency,

```math
\int \mathrm{LDOS}(ω') \frac{Γ_w/π}{(ω'-ω)^2 + Γ_w^2}\, dω' = \operatorname{Im}\left(b^† A(ω + iΓ_w)^{-1} b\right),
```

by contour integration, because ``A^{-1}`` is analytic in the upper half-plane for passive media [4]. The response to a resonance saturates at
``1/Q_\mathrm{eff} = 1/Q + 1/Q_\mathrm{bw}``.

- **Implementation**: [`averaged_ldos`](@ref TopologyOptimizationHelper.Solve.averaged_ldos), also the quantity bounded by `ldos_bound(problem; q_bandwidth)`.
- **Assumes** passive materials. With the PML at fixed frequency, the identity holds up to ``O(1/Q_\mathrm{bw})``.
- **As an objective** at a fixed window it rewards ``Q`` only up to about ``Q_\mathrm{bw}``, which would otherwise have to be raised by a schedule. The
  pole-matched objective sets the window from the resonance instead.

## Retraction

[`retract`](@ref TopologyOptimizationHelper.Optimize.retract) solves ``δ(p) = \operatorname{Re} \hat ω_0(p) - ω = 0`` by Newton's method along ``\nabla δ``, with an active set for the
bounds: a pixel that the step would push past 0 or 1 is held there and the step recomputed.

- **Stops** within 0.1 linewidth, usually after one Newton step, which costs one factorization; also when a step fails to halve ``|δ|``, or after 20 steps.
- **Tolerance**: converging to ``10^{-6}`` linewidths took about 3 factorizations per trial point and gave 1.5–4 times lower LDOS for the same number of
  factorizations (2D: 8 seeds × 3 cases; 3D: 3 seeds; 1D). Without retraction the iterates drift off the ridge.
- **Fails** when every free pixel is at a bound, in which case it returns the best clamped step.

## Bound-constrained L-BFGS

[`lbfgs_box`](@ref TopologyOptimizationHelper.Optimize.lbfgs_box) is limited-memory BFGS [5] on the free variables, with a strong-Wolfe line search [2, algorithms 3.5–3.6]
along the path projected onto ``[0,1]^n``. During the climb, the initial Hessian contains the gradient of the detuning as a known stiff direction, with the
curvature ``Γ^2/(δ^2 + Γ^2)^2`` of a single Lorentzian, so that the optimizer does not have to learn it by overshooting.

- **Assumes** a smooth objective. A switch of the dominant pole violates this; the memory is cleared after a failed line search.
- **Parameters**: 10 correction pairs. A memory of 30–300 brought no improvement (see [What did not work](notes.md)).

# Design parameterization

## Filter and projection

The filter is a normalized conic (hat) convolution [6], ``W_{ij} ∝ \max(0, 1 - r_{ij}/R)``, over the nodes of the design region. The projection is the smoothed step
[7]

```math
P_β(\tilde ρ) = \frac{\tanh(βη) + \tanh(β(\tilde ρ - η))}{\tanh(βη) + \tanh(β(1-η))}, \qquad η = \tfrac{1}{2} \text{ by default}.
```

- **Implementation**: `filter_radius` of [`DesignRegion`](@ref), and [`TanhProjection`](@ref).
- **Assumes** that `filter_radius` exceeds the grid spacing; below it the filter is the identity.
- **Limits**: the filter discourages features smaller than ``R`` but does not strictly enforce a minimum solid and void width. The robust
  formulation of Ref. 7, which does, is not implemented. At finite ``β`` some material remains gray.

## Subpixel-smoothed projection

At ``β = ∞`` the projection is a step and its gradient vanishes almost everywhere. Following Hammond *et al.* [8], a pixel whose distance to the interface,
``d = (η - \tilde ρ)/|\nabla \tilde ρ|``, is below a smoothing radius takes the fill-weighted average of the values on both sides. The material then changes
smoothly as an interface moves, and binary designs have a nonzero gradient.

- **Implementation**: [`SubpixelProjection`](@ref TopologyOptimizationHelper.Design.SSP.SubpixelProjection), with a radius of 0.55 grid spacings. `optimize_binary` applies it
  automatically.
- **Assumes** a filtered density, so that ``\nabla \tilde ρ`` exists.
- **Limits**: pixels on an interface keep intermediate values, which represent an edge between nodes. Only those pixels have a gradient, so a binary stage moves
  boundaries and cannot nucleate a hole inside a uniform region; the gray stages do that.

# Reduced systems and solvers

## Symmetry reduction

If the design region, the background and the source are symmetric under mirrors, ``C_2`` or ``C_4``, the problem is restricted to fields of the source's symmetry:
``P^T K P - ω^2 P^T M P``, with ``P`` the signed map from orbits to unknowns.

- **Exact** for the LDOS of the source and for every mode it can excite. Modes of other symmetry classes are removed.
- **Assumes** that the source has a definite parity under each symmetry. Otherwise the full grid is solved and a message says so.
- **Measured**: 5625 → 1444 unknowns and 40 → 11 ms per evaluation (2D, two mirrors, 75 × 75 nodes). Three mirrors in 3D reduce
  140 608 unknowns to 17 576 (resolution 20).
- **Caution**: an imposed symmetry can exclude the best design [9].

## Condensation

Only the design changes between evaluations. All unknowns that it does not touch (background and PML) are eliminated once by a Schur complement,

```math
\left(A_{II}(λ) - Σ(λ)\right) x = b, \qquad Σ(λ) = A_{IE}\, A_{EE}(λ)^{-1} A_{EI}, \qquad λ = ω^2 ,
```

as in Ref. 10. ``Σ`` is interpolated in ``λ`` over the segment from ``ω`` to ``ω + iΓ_t``, because the objective is evaluated at a complex frequency that changes with
the design.

- **Implementation**: [`condense`](@ref TopologyOptimizationHelper.Optimize.condense). The optimizers call it themselves; call it directly to share the set-up between runs.
- **Accuracy**: LDOS and gradient agree with the full problem to ``10^{-7}`` or better. The reported LDOS, resonance and ``Q`` come from the full problem.
- **Measured** (3D cube, three mirrors, Pardiso on 4 threads, resolution 20, finished design): 81 900 → 8 428 unknowns, 2.7 → 0.47 s per evaluation, after a
  set-up of 35 s.
- **Fails** when the exterior has a sharp resonance of its own near ``ω``. The package then warns and solves the full problem.

## Resonances

[`resonance`](@ref) computes the eigenvalue of ``K u = ω_0^2 M u`` nearest to a guess by shift-invert Arnoldi iteration [11], then refines it with the
complex-symmetric Rayleigh quotient ``u^T K u / u^T M u``, whose error is quadratic in the eigenvector error.

- **Cost**: one factorization, plus one solve per Arnoldi step.
- **Fails** by returning a neighbouring mode if the guess is poor; compare `mode.ω` with the guess. The field `converged` reports the Arnoldi residual test.
- The optimizers call it once, at the end, with ``\hat ω_0`` as the guess.

## Linear solvers

The default is UMFPACK [12], an unsymmetric multifrontal LU. `set_linear_solver!(:pardiso)` selects the MKL implementation of PARDISO [13], a multithreaded
``LDL^T`` that uses ``A = A^T``. [`set_linear_solver!`](@ref) changes the choice.

- **Measured** (2D, 4 threads): factorizations 6 times faster than UMFPACK at 22 500 and 90 000 unknowns, and whole `optimize_gray` runs about 3 times faster at
  resolution 30.
- **Caution**: with one thread Pardiso is slower than UMFPACK. It requires an x86-64 processor.

# Upper bounds

## `ldos_bound`

[`ldos_bound`](@ref) computes a number that the LDOS of no structure in the design region can exceed, whether gray or binary. The polarization in any structure satisfies
power conservation over every subregion. Maximizing the LDOS over all polarizations that satisfy these constraints is a quadratically constrained
quadratic program, and its Lagrange dual, which is convex, is an upper bound [14, 15].

- **Assumes** the scalar Helmholtz equation, and either material loss or a finite `q_bandwidth`. For a lossless material at a single frequency the bound is `Inf`,
  because ``Q`` is unbounded.
- **Valid** at every feasible dual point, so an unconverged run gives a looser bound but not a wrong one.
- **Cost**: one solve per design node and a dense factorization per iteration. A region of 3 × 3 wavelengths (2025 nodes) takes about 10 s.
  With `symmetric = true`, only designs with the problem's symmetry are bounded.
- **Tightness** (2D, source at the centre, resolution 16–30): for the bandwidth-averaged LDOS of lossless materials, optimized designs come within a factor 1.6–1.9 of
  the bound, consistent with the nearly tight bounds of Ref. 16. For a single frequency with ``ε = 6 + 10^{-4}i`` the gap is a factor 5 for the best starts and 12 for
  random ones.
- **Not a starting point**: the dual solution is not a physical structure, and optimizing from it is not reliably better than from a random start.

Tables are in [`src/bounds/`](https://github.com/georg157/TopologyOptimizationHelper.jl/tree/main/src/bounds).

# References

1. P.-A. Absil, R. Mahony and R. Sepulchre, *Optimization Algorithms on Matrix Manifolds*, Princeton University Press (2008).
2. J. Nocedal and S. J. Wright, *Numerical Optimization*, 2nd ed., Springer (2006).
3. P. Feldmann and R. W. Freund, "Efficient linear circuit analysis by Padé approximation via the Lanczos process," *Proc. EURO-DAC*, 170 (1994).
4. X. Liang and S. G. Johnson, "Formulation for scalable optimization of microcavities via the frequency-averaged local density of states,"
   [*Opt. Express* **21**, 30812 (2013)](https://doi.org/10.1364/OE.21.030812).
5. D. C. Liu and J. Nocedal, "On the limited memory BFGS method for large scale optimization,"
   [*Math. Program.* **45**, 503 (1989)](https://doi.org/10.1007/BF01589116).
6. B. Bourdin, "Filters in topology optimization," [*Int. J. Numer. Methods Eng.* **50**, 2143 (2001)](https://doi.org/10.1002/nme.116).
7. F. Wang, B. S. Lazarov and O. Sigmund, "On projection methods, convergence and robust formulations in topology optimization,"
   [*Struct. Multidiscip. Optim.* **43**, 767 (2011)](https://doi.org/10.1007/s00158-010-0602-y).
8. A. M. Hammond, A. Oskooi, I. M. Hammond, M. Chen, S. E. Ralph and S. G. Johnson, "Unifying and accelerating level-set and density-based topology
   optimization by subpixel-smoothed projection," [arXiv:2503.20189](https://arxiv.org/abs/2503.20189) (2025).
9. A. Amaolo *et al.*, "Gearbox cavities: Ultrahigh wave confinement via broken rotational symmetry,"
   [arXiv:2610.42003](https://arxiv.org/abs/2610.42003) (2026).
10. N. Zhao, S. Boutami and S. Fan, "Accelerating adjoint variable method based photonic optimization with Schur complement domain decomposition,"
    [*Opt. Express* **27**, 20711 (2019)](https://doi.org/10.1364/OE.27.020711).
11. Y. Saad, *Numerical Methods for Large Eigenvalue Problems*, revised ed., SIAM (2011).
12. T. A. Davis, "Algorithm 832: UMFPACK V4.3, an unsymmetric-pattern multifrontal method,"
    [*ACM Trans. Math. Softw.* **30**, 196 (2004)](https://doi.org/10.1145/992200.992206).
13. O. Schenk and K. Gärtner, "Solving unsymmetric sparse systems of linear equations with PARDISO," [*Future Gener. Comput. Syst.* **20**, 475 (2004)](https://doi.org/10.1016/j.future.2003.07.011).
14. Z. Kuang and O. D. Miller, "Computational bounds to light–matter interactions via local conservation laws,"
    *Phys. Rev. Lett.* **125**, 263607 (2020), [arXiv:2008.13325](https://arxiv.org/abs/2008.13325).
15. P. Chao, B. Strekha, R. Kuate Defo, S. Molesky and A. W. Rodriguez, "Physical limits in electromagnetism,"
    [*Nat. Rev. Phys.* **4**, 543 (2022)](https://doi.org/10.1038/s42254-022-00468-w).
16. P. Chao, R. Kuate Defo, S. Molesky and A. W. Rodriguez, "Maximum electromagnetic local density of states via material structuring,"
    [*Nanophotonics* **12**, 549 (2023)](https://doi.org/10.1515/nanoph-2022-0600).
