# Cavity problems and their evaluation: objectives, the frequency constraint, gradients.

"""
    CavityProblem(physics, design, source, ω; normalize=true)

Everything needed to evaluate a cavity design:
`physics` (an [`AbstractResonanceProblem`](@ref)), a [`DesignRegion`](@ref), the source
vector `b`, and the target frequency `ω`. With `normalize=true` LDOS values are reported
as enhancements over the vacuum LDOS of the same source.

`source` is given on the full grid. For a [`SymmetryReduced`](@ref) `physics` it is stored
reduced (`Pᵀb`), and it must be symmetric.
"""
struct CavityProblem{P <: AbstractResonanceProblem, D <: DesignRegion}
    physics::P
    design::D
    source::Vector{ComplexF64}
    ω::Float64
    ldos_scale::Float64
end
function CavityProblem(physics::AbstractResonanceProblem, design::DesignRegion, b, ω::Real; normalize::Bool = true)
    b = ComplexF64.(vec(b))
    length(b) == parameter_length(physics) || throw(DimensionMismatch("source length ≠ number of grid nodes"))
    if physics isa SymmetryReduced
        _reduce_symmetric(physics, b) === nothing &&
            throw(ArgumentError("the source is not invariant under the symmetry of the reduced problem"))
        b = ComplexF64.(transpose(physics.P) * b)
    end
    scale = normalize ? vacuum_ldos(physics, ω, b) : 1.0
    CavityProblem(physics, design, b, Float64(ω), scale)
end

"""
    CavityProblem(grid, design, source, ω; symmetry_reduction=true, kwargs...)

Convenience constructor using [`ScalarHelmholtz`](@ref) with the PML evaluated at `ω`.
If the design region has symmetries and the background permittivity and the source are
invariant under them, the problem is solved on the symmetric fields only
([`SymmetryReduced`](@ref)). That is exact for the LDOS of the source and its resonances, and
it makes every solve several times cheaper. Set `symmetry_reduction=false` to solve on the
full grid (same results up to round-off).
"""
function CavityProblem(g::Grid, design::DesignRegion, b, ω::Real; symmetry_reduction::Bool = true, kw...)
    prob = ScalarHelmholtz(g; ω_pml = ω)
    if symmetry_reduction && !isempty(design.symmetry)
        P = symmetry_map(g, trues(size(g)), design.symmetry)
        red = SymmetryReduced(prob, P)
        symmetric_source = _reduce_symmetric(red, ComplexF64.(vec(b))) !== nothing
        if symmetric_source && _reduce_symmetric(red, design.ε_background) !== nothing
            return CavityProblem(red, design, b, ω; kw...)
        end
        symmetric_source || @info "Solving on the full grid: the source is not symmetric under $(design.symmetry)." * (
            any(iseven, g.n) ? " The grid has an even number of nodes along an axis, so its centre is not a node." : ""
        )
    end
    CavityProblem(prob, design, b, ω; kw...)
end

# --------------------------------------------------------------------------------------
# --------------------------------------------------------------------------------------
# Objectives, constraints, mode selection

"""
Objective choices (`objective=` keyword of [`optimize_cavity`](@ref)):

- `:fixed_frequency_ldos` — LDOS at the fixed target frequency ω.
- `:averaged_ldos` — bandwidth-averaged LDOS at ω ([`averaged_ldos`](@ref); needs
  `q_bandwidth`): LDOS at the complex frequency ω(1 + i/2q_bandwidth). Rewards Q only up to
  ≈ q_bandwidth, is well conditioned, and needs no eigensolve or frequency constraint
  (use `constraint=:none`).
- `:resonant_ldos` — LDOS evaluated at the real part of the selected resonance, Re ω₀
  (the "modified LDOS" of the paper).
- `:modal_ldos` — single-mode (Purcell Q/V) approximation of `:resonant_ldos` computed from
  the eigenpair alone ([`modal_ldos`](@ref)): well conditioned at any Q, but only
  meaningful (positive) once one mode dominates, and rough near mode crossings.

There is no Q objective. Q = Re ω₀/(−2 Im ω₀) is ill-conditioned: its gradient grows like Q²,
it is unbounded for lossless designs, and its value is lost to round-off once Im ω₀ nears the
eigenvalue's precision. Like every eigenvalue objective, it is also non-differentiable where
modes cross and needs mode tracking; Liang & Johnson (Opt. Express 21, 30812 (2013)) avoid both
by optimizing the LDOS instead. Q alone also ignores the mode volume and the coupling to the
source. Use [`quality_factor`](@ref) to report Q.

With `logscale=true` the logarithm of the objective is maximized (recommended: the LDOS
spans many orders of magnitude during an optimization).
"""
const OBJECTIVES = (:fixed_frequency_ldos, :averaged_ldos, :resonant_ldos, :modal_ldos)

# objectives computed from a driven solve alone (no resonance needed)
const _DRIVEN_OBJECTIVES = (:fixed_frequency_ldos, :averaged_ldos)

"""
Constraint choices (`constraint=` keyword); all are normalized as c = (Re ω₀ − ω)/ω:

- `:none`
- `:equality` — Re ω₀ = ω (default)
- `:above` — Re ω₀ ≥ ω  (paper-v1 default, `sgn=1`)
- `:below` — Re ω₀ ≤ ω  (paper-v1 `sgn=-1`)
- `:linewidth` — |Re ω₀ − ω| ≤ −Im ω₀: the target lies within the resonance's half-width at
  half maximum. Scale-free (it tightens by itself as Q grows) and has no tolerance to choose;
  `constraint_tol` is not used. Two smooth inequalities, so use a direct algorithm (`:CCSAQ`, `:MMA`).
"""
const CONSTRAINTS = (:none, :equality, :above, :below, :linewidth)

"""
Mode selection (`mode=` keyword). Both rules are *functions of the design alone* while an
(inner) optimization runs, as conservative optimizers (CCSA/MMA) and line searches require:

- `:nearest` — the resonance whose ω₀² is nearest the target ω² (paper-v1 behavior).
- `:overlap` — among the few resonances nearest the *reference* frequency, the
  one with the largest overlap with the *reference* eigenvector. The reference is frozen
  during each augmented-Lagrangian subproblem and refreshed between subproblems, so the
  same physical mode is followed across mode crossings and large frequency excursions.

- `:purcell` — among the 3 resonances nearest ω, the one with the largest single-mode peak
  LDOS, |(bᵀu)²/(uᵀMu)| / (|ω₀| |Im ω₀|) ∝ coupling × Q/V: the mode that would give the most
  LDOS once tuned to ω. Unlike `:nearest` (complex distance |ω₀² − ω²|), it does not confuse a
  sharp, slightly detuned mode with a broad one at the same distance, and since it ranks
  modes by (an estimate of) the objective, switching modes barely changes the objective.
  Costs no extra factorization (one Arnoldi run for 3 modes instead of 1).

Defaults: `:purcell` under `:linewidth` (the default constraint), `:nearest` under
`:equality` and `:none`, `:overlap` under `:above`/`:below`. On the three 2D benchmark
problems (res 30, 4 starts each) `:purcell` brought every centred-source run to Q ≈ 1.1·10⁵
where `:nearest` left half of them near 7·10⁴.

Measured on the 2D emitter problem (8 starts, 1500 evaluations, augmented Lagrangian):
with `:overlap` the tracked frequency jumped by more than 2 % 40–118 times per run, the
penalty climbed to its maximum and most runs stalled at Q ≈ 50–150 (geometric-mean LDOS 230).
With `:nearest` every run reached Q ≥ 5·10⁴ (geometric mean 4.5·10⁴). Under the frequency
constraint the nearest mode is the one the constraint is about, and with
[`SymmetryReduced`](@ref) problems modes that the source cannot excite are excluded anyway.
`:overlap` remains the default under the inequality constraints `:above`/`:below`: there the
mode may legitimately sit far from ω, and the mode nearest ω can be a different one.
"""
const MODE_SELECTIONS = (:nearest, :overlap, :purcell)

_default_mode(constraint) = constraint == :linewidth ? :purcell : constraint in (:above, :below) ? :overlap : :nearest

"""
    PrecisionLimitError(value, Q)

Thrown by [`evaluate!`](@ref) when the objective is not finite or, with `logscale`, not
positive. For a lossless cavity this happens once Q is so large (≳ 1e13–1e14 at moderate
resolution) that Im ω₀ ≈ Re ω₀ / 2Q drops below the round-off error of the eigenvalue, so
Q, the LDOS at Re ω₀ and the modal LDOS are all noise. [`optimize_cavity`](@ref) catches
it and returns the best iterate so far with return code `:PRECISION_LIMIT`. To go further,
regularize physically: give the material some loss (complex `ε_max`), which caps
Q ≲ Re ε / Im ε.
"""
struct PrecisionLimitError <: Exception
    value::Float64
    Q::Float64
end
Base.showerror(io::IO, e::PrecisionLimitError) = print(
    io,
    "PrecisionLimitError: objective value $(e.value) at Q ≈ $(e.Q) is not resolvable in double precision ",
    "(Im ω₀ is at round-off level); add material loss (complex ε_max) to cap Q",
)

"""
    Evaluation

Everything computed at one design point. Cached so that objective and constraint calls at
the same point share one set of solves.
"""
struct Evaluation
    p::Vector{Float64}
    ε::Vector{ComplexF64}
    objective::Float64           # transformed (log if requested) objective
    objective_gradient::Vector{Float64}
    value::Float64               # untransformed: LDOS enhancement or Q
    resonance::Union{Nothing, Resonance}
    constraint::Float64          # (Re ω₀ − ω)/ω, NaN when not computed
    constraint_gradient::Vector{Float64}
    linewidth::Float64           # −Im ω₀/ω: the resonance's half-width at half maximum
    linewidth_gradient::Vector{Float64}
end

"""
    CavityEvaluator(problem; objective=:resonant_ldos, logscale=false, mode=:nearest,
                    track_resonance=true, q_bandwidth=Inf)

Evaluates objective, frequency constraint and their gradients at design points, caching
the last point and recording a history. The mode reference (`u_ref`, `ω_ref`) is only
changed by [`set_reference!`](@ref), never implicitly by an evaluation.
"""
mutable struct CavityEvaluator{C <: CavityProblem}
    problem::C
    objective::Symbol
    logscale::Bool
    track_resonance::Bool
    mode::Symbol
    q_bandwidth::Float64
    last::Union{Nothing, Evaluation}
    u_ref::Union{Nothing, Vector{ComplexF64}}
    ω_ref::Float64
    history_value::Vector{Float64}
    history_ω::Vector{ComplexF64}
    history_constraint::Vector{Float64}
    factorization::Any                 # last LU, reused for its symbolic analysis
    eig_start::Union{Nothing, Vector{ComplexF64}}   # Arnoldi start: the last modes (`:purcell`)
    solver_stats::Dict{Symbol, Int}
end

# A field given on the full grid, as a vector of the (possibly reduced) linear systems.
_system_vector(::AbstractResonanceProblem, u) = u
_system_vector(p::SymmetryReduced, u) = length(u) == system_size(p) ? u : (transpose(p.P) * u) ./ p.multiplicity

function CavityEvaluator(
    c::CavityProblem;
    objective::Symbol = :resonant_ldos,
    logscale::Bool = false,
    track_resonance::Bool = true,
    mode::Symbol = :nearest,
    u0 = nothing,
    q_bandwidth::Real = Inf,
)
    objective in OBJECTIVES || throw(ArgumentError("objective must be one of $OBJECTIVES"))
    mode in MODE_SELECTIONS || throw(ArgumentError("mode must be one of $MODE_SELECTIONS"))
    objective == :averaged_ldos &&
        !(0 < q_bandwidth < Inf) &&
        throw(ArgumentError("objective=:averaged_ldos needs a finite q_bandwidth > 0"))
    CavityEvaluator(
        c,
        objective,
        logscale,
        track_resonance || !(objective in _DRIVEN_OBJECTIVES),
        mode,
        Float64(q_bandwidth),
        nothing,
        u0 === nothing ? nothing : _system_vector(c.physics, ComplexF64.(vec(u0))),
        c.ω,
        Float64[],
        ComplexF64[],
        Float64[],
        nothing,
        nothing,
        Dict(:evaluations => 0, :direct => 0, :gmres => 0, :refactor => 0),
    )
end

"""
    set_reference!(evaluator, resonance)

Make `resonance` the reference mode for `:overlap` selection (and the warm start for
`:nearest`). Clears the evaluation cache.
"""
function set_reference!(ev::CavityEvaluator, r::Resonance)
    ev.u_ref = r.u
    ev.ω_ref = real(r.ω)
    ev.last = nothing
    ev
end

# Shift of the single factorization per design: the frozen reference frequency (`:overlap`
# tracking), else the frequency of the driven solve (the target ω, or the complex ω + iΓ of
# the averaged LDOS, so that its solve is a direct one).
function _shift(ev::CavityEvaluator)
    ev.track_resonance && ev.mode == :overlap && ev.u_ref !== nothing && return complex(ev.ω_ref)
    ev.objective == :averaged_ldos ? complex_frequency(ev.problem.ω, ev.q_bandwidth) : complex(ev.problem.ω)
end

function _select_resonance(ev::CavityEvaluator, ε, S::ShiftedSolver)
    c = ev.problem
    if ev.mode == :purcell
        # Arnoldi starts from the modes of the last evaluation (a nearby design), with some
        # source mixed in for modes that move in: about a third fewer solves, same modes.
        all = _resonances(c.physics, ε, S.σ; F = S.F, x0 = something(ev.eig_start, c.source))
        conv = filter(r -> r.converged, all)
        isempty(conv) || (ev.eig_start = sum(r.u for r in conv) .+ 1e-3 .* c.source ./ norm(c.source))
        rs = filter(r -> imag(r.ω) < 0, conv)
        isempty(rs) && return resonance(c.physics, ε, S.σ; x0 = c.source, F = S.F)
        strength(r) = abs(sum(c.source .* r.u)^2 / _bilinear_mass(c.physics, ε, r.u, r.u)) / (abs(r.ω) * -imag(r.ω))
        return rs[argmax(strength.(rs))]
    elseif ev.mode == :nearest || ev.u_ref === nothing
        resonance(c.physics, ε, S.σ; x0 = something(ev.u_ref, c.source), F = S.F)
    else
        resonance(c.physics, ε, S.σ; u_prev = ev.u_ref, F = S.F)
    end
end

"""
    evaluate!(evaluator, p) -> Evaluation

Objective, constraint and gradients at `p` from **one** sparse factorization: `A(σ)` at the
shift σ (target ω, or the frozen reference frequency) serves the shift-invert eigensolve
and, through [`ShiftedSolver`](@ref), the LDOS solves at ω or Re ω₀. Its symbolic analysis
is reused from the previous evaluation.
"""
function evaluate!(ev::CavityEvaluator, p::AbstractVector)
    last = ev.last
    last !== nothing && last.p == p && return last
    c = ev.problem
    prob, design, b, ω = c.physics, c.design, c.source, c.ω
    ε = permittivity(design, p)
    # an exactly singular A(σ) is a mode at σ with no linewidth: the round-off floor
    S = try
        ShiftedSolver(prob, ε, _shift(ev); F = ev.factorization)
    catch err
        err isa SingularException && throw(PrecisionLimitError(Inf, Inf))
        rethrow()
    end
    ev.factorization = S.F

    res = ev.track_resonance ? _select_resonance(ev, ε, S) : nothing
    gω₀ = res === nothing ? ComplexF64[] : resonance_gradient(prob, ε, res)

    value, gε = if ev.objective == :fixed_frequency_ldos
        L, g, _, _ = ldos_gradient(prob, ε, ω, b; solver = S)
        L / c.ldos_scale, g ./ c.ldos_scale
    elseif ev.objective == :averaged_ldos
        L, g, _, _ = ldos_gradient(prob, ε, complex_frequency(ω, ev.q_bandwidth), b; solver = S)
        L / c.ldos_scale, g ./ c.ldos_scale
    elseif ev.objective == :resonant_ldos
        S.mode = (res.ω^2, res.u, _bilinear_mass(prob, ε, res.u, res.u))
        L, g, dLdω, _ = ldos_gradient(prob, ε, real(res.ω), b; solver = S)
        L / c.ldos_scale, (g .+ dLdω .* gω₀) ./ c.ldos_scale
    else # :modal_ldos
        # the eigenvector enters directly: polish it beyond the Arnoldi tolerance
        rm = refine_resonance(prob, ε, res::Resonance, S.F)
        L, g, _, fallback = modal_ldos_gradient(prob, ε, rm, b; F = S.F, σ = S.σ)
        fallback && (S.stats[:refactor] += 1)
        L / c.ldos_scale, g ./ c.ldos_scale
    end

    # round-off floor: a linewidth below ~100 ulps of ω₀ (Q ≳ 10¹³) is noise, whatever the scaling
    roundoff = res !== nothing && -imag(res.ω) < 100eps() * abs(res.ω)
    if !isfinite(value) || (ev.logscale && value <= 0) || roundoff
        throw(PrecisionLimitError(value, res === nothing ? NaN : quality_factor(res)))
    end
    f, gf = ev.logscale ? (log(value), gε ./ value) : (value, gε)
    gp = design_vjp(design, p, gf)
    cval, gc = res === nothing ? (NaN, Float64[]) : ((real(res.ω) - ω) / ω, design_vjp(design, p, gω₀) ./ ω)
    # −Im ω₀ = Re(i Σ gω₀ δε) to first order
    wval, gw = res === nothing ? (NaN, Float64[]) : (-imag(res.ω) / ω, design_vjp(design, p, im .* gω₀) ./ ω)

    e = Evaluation(copy(p), ε, f, gp, value, res, cval, gc, wval, gw)
    ev.last = e
    push!(ev.history_value, value)
    push!(ev.history_ω, res === nothing ? complex(NaN, NaN) : res.ω)
    push!(ev.history_constraint, cval)
    ev.solver_stats[:evaluations] += 1
    for k in (:direct, :gmres, :refactor)
        ev.solver_stats[k] += S.stats[k]
    end
    e
end

# --------------------------------------------------------------------------------------
# Pole-matched objective (no eigensolve)

"""
    PoleObjective(problem; q_bandwidth=nothing)

Callable objective `o(p, g) -> f` for [`lbfgs_box`](@ref): `f = log L`, with the gradient
written into `g`. One factorization of `A(ω)` per call, no eigensolve.

* `q_bandwidth === nothing` (climb): the LDOS at `ω + iW`, `W = |ω̂₀ − ω|`, with ω̂₀ the
  [`source_pole`](@ref). This is the LDOS averaged over a Lorentzian as wide as the
  pole's distance from the target: on target (`δ = Re ω̂₀ − ω = 0`) it is the LDOS
  averaged over the mode's own linewidth, and detuning lowers it smoothly. `W` depends on
  `δ² + Γ²` only, so the objective is smooth even where the estimate crosses the real axis.
* `q_bandwidth = Q` (escape): the LDOS averaged over a fixed band of width `ω/Q`,
  [`averaged_ldos`](@ref).

After each call `o.stiff` holds `(∇δ, a)`: the gradient of the detuning in `p` and the
single-pole curvature `−∂²f/∂δ² ≈ a = Γ²/(δ² + Γ²)²` along it (`nothing` for the escape).
`o.pole` holds ω̂₀, and `o.history` the per-call `L` and ω̂₀.
"""
mutable struct PoleObjective{C <: CavityProblem}
    problem::C
    q_bandwidth::Union{Nothing, Float64}
    factorization::Any
    pole::ComplexF64
    stiff::Any
    pinned::Bool          # on the ridge δ = 0: gradient projected along it (see `retract`)
    factorizations::Int
    history::NamedTuple{(:value, :ω₀), Tuple{Vector{Float64}, Vector{ComplexF64}}}
    last::Any             # (p, solver, ω̂, ∇ω̂, x) of the last retraction, reused by the evaluation at p
end
PoleObjective(c::CavityProblem; q_bandwidth = nothing, pinned = false) = PoleObjective(
    c,
    q_bandwidth === nothing ? nothing : Float64(q_bandwidth),
    nothing,
    complex(NaN, NaN),
    nothing,
    pinned,
    0,
    (value = Float64[], ω₀ = ComplexF64[]),
    nothing,
)

function (o::PoleObjective)(p::AbstractVector, g::AbstractVector)
    c = o.problem
    prob, design, b, ω = c.physics, c.design, c.source, c.ω
    ε = permittivity(design, p)
    last, o.last = o.last, nothing
    reuse = o.q_bandwidth === nothing && last !== nothing && last[1] == p
    if reuse
        S = last[2]
    else
        S = ShiftedSolver(prob, ε, ω; F = o.factorization)
        o.factorization = S.F
        o.factorizations += 1
    end
    if o.q_bandwidth !== nothing
        L, gε, _, _ = ldos_gradient(prob, ε, complex_frequency(ω, o.q_bandwidth), b; solver = S)
        ω̂, o.stiff = complex(NaN, NaN), nothing
    else
        ω̂, gω̂, x, (y, w) = reuse ? last[3] : source_pole(prob, ε, ω, b; solver = S)
        e = ω̂ - ω
        W = abs(e)
        ωc = ω + im * W
        u = x ./ norm(x)
        S.mode = (ω̂^2, u, _bilinear_mass(prob, ε, u, u))   # deflates the pole from the GMRES solve at ωc
        L, gε, _, v = ldos_gradient(prob, ε, ωc, b; solver = S, x0 = _krylov_guess(prob, ε, ω, ωc, b, x, y, w))
        λ = isreal(b) ? v : solve(S, ωc, conj(b))
        dz = 2ωc * _bilinear_mass(prob, ε, λ, v)          # ∂z/∂ω at ωc;  ∂L/∂W = Re(∂z/∂ω)
        gε = gε .+ real(dz) .* ((conj(e) / W) .* gω̂)        # δW = Re(conj(e)/W ⋅ δω̂₀)
        δ, Γ = real(e), -imag(ω̂)
        o.stiff = (design_vjp(design, p, gω̂), Γ^2 / (δ^2 + Γ^2)^2)
    end
    L /= c.ldos_scale
    (isfinite(L) && L > 0) || throw(PrecisionLimitError(L, NaN))
    g .= design_vjp(design, p, gε ./ (c.ldos_scale * L))
    if o.pinned && o.stiff !== nothing   # tangent to δ = 0; the stiff direction is then not in the problem
        _tangent!(g, o.stiff[1], p)
        o.stiff = nothing
    end
    o.pole = ω̂
    push!(o.history.value, L)
    push!(o.history.ω₀, ω̂)
    log(L)
end

# Tangent gradient on the ridge with bounds: g − μd, where the scalar μ makes the box-clipped
# direction tangent, Σ dᵢ clip(gᵢ − μdᵢ) = 0 (clip: ≥ 0 at a lower bound, ≤ 0 at an upper
# one). That sum is monotone in μ, so bisection finds it; μ is then exact on the unclipped
# set. The optimizer holds exactly the pixels whose entry points outward of their bound, so a
# step along the rest leaves δ unchanged to first order. Without pixels at bounds this is the
# orthogonal projection g − (g⋅d / d⋅d) d.
function _tangent!(g, d, p)
    lo, up = p .<= 0, p .>= 1
    clip(μ) = (x = g .- μ .* d; @. ifelse(lo, max(x, 0), ifelse(up, min(x, 0), x)))
    φ(μ) = dot(d, clip(μ))
    μ = dot(g, d) / dot(d, d)
    a, b, h = μ, μ, abs(μ) + 1
    while φ(a) < 0
        a -= h
        h *= 2
    end
    while φ(b) > 0
        b += h
        h *= 2
    end
    for _ in 1:200
        m = (a + b) / 2
        (m == a || m == b) && break
        φ(m) > 0 ? (a = m) : (b = m)
    end
    μ = (a + b) / 2
    free = .!(lo .| up) .| (lo .& (g .- μ .* d .> 0)) .| (up .& (g .- μ .* d .< 0))
    dd = sum(abs2, d[free])
    dd > 0 && (μ = dot(g[free], d[free]) / dd)
    g .-= μ .* d
end

# The best A(ωc)⁻¹b in span{x, y, w} (x = A⁻¹b, y = A⁻¹Mx, w = A⁻¹My at ω): with
# A(ωc) = A(ω) − ΔM, Δ = ωc² − ω², the images of x, y, w are b − ΔMx, Mx − ΔMy, My − ΔMw, so
# the least-squares fit costs three mass products and no solve. These are the first vectors
# of the Krylov space that GMRES would build; at moderate Q they already give A(ωc)⁻¹b to
# 1e-7 or better (at very high Q, x, y and w are nearly parallel and `solve` falls back).
function _krylov_guess(prob, ε, ω, ωc, b, x, y, w)
    Δ = ωc^2 - ω^2
    Mx, My, Mw = _mass_times(prob, ε, x), _mass_times(prob, ε, y), _mass_times(prob, ε, w)
    C = hcat(b .- Δ .* Mx, Mx .- Δ .* My, My .- Δ .* Mw)
    hcat(x, y, w) * (C \ b)
end

"""
    retract(o::PoleObjective, p; tol=1e-6) -> p′

Newton's method on the detuning δ(p) = Re ω̂₀ − ω along its own gradient, restricted to the
pixels free to move (a pixel the step would push past a bound is held at it, so the step
stays an exact Newton step): the nearest point of the ridge δ = 0 (to `tol` linewidths).
Each step costs one factorization and the three pole solves; the evaluation at the returned
point reuses the last of them. Quadratic convergence; it also stops when a step fails to halve
|δ| (round-off: at Q ~ 10⁹, 10⁻⁶ linewidths is below double precision); at most 20 steps.
"""
function retract(o::PoleObjective, p::AbstractVector; tol = 1e-6)
    c = o.problem
    prob, design, b, ω = c.physics, c.design, c.source, c.ω
    q = collect(Float64, p)
    δprev = Inf
    for _ in 1:20
        ε = permittivity(design, q)
        S = ShiftedSolver(prob, ε, ω; F = o.factorization)
        o.factorization = S.F
        o.factorizations += 1
        pole = source_pole(prob, ε, ω, b; solver = S)
        δ, Γ = real(pole[1]) - ω, -imag(pole[1])
        o.last = (copy(q), S, pole)
        # converged, or at round-off: Newton converges quadratically, so a step that does not
        # halve |δ| means δ is no longer resolved in double precision
        (abs(δ) <= tol * abs(Γ) || abs(δ) > abs(δprev) / 2) && break
        δprev = δ
        # minimum-norm Newton step on the free pixels; a pixel the step would push past a
        # bound is held there and the step recomputed without it (exact Newton on the rest)
        d = design_vjp(design, q, pole[2])
        free = (q .> 0 .|| δ .* d .> 0) .& (q .< 1 .|| δ .* d .< 0)
        any(free) || break
        while any(free)
            step = q .- (δ / sum(abs2, d[free])) .* (d .* free)
            out = free .& ((step .< 0) .| (step .> 1))
            any(out) || (q .= step; break)
            free .&= .!out
        end
    end
    q
end
