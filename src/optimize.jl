# Cavity optimization: objectives, the frequency constraint, and NLopt drivers.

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
        rs = filter(r -> r.converged && imag(r.ω) < 0, _resonances(c.physics, ε, S.σ; F = S.F, x0 = c.source))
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
    S = ShiftedSolver(prob, ε, _shift(ev); F = ev.factorization)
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
# Results

"""
    CavityResult

Fields: `p` (design variables), `ε` (permittivity, `size(grid)`), `value` (final LDOS
enhancement or Q), `resonance` (selected [`Resonance`](@ref)), `Q`, `constraint`
((Re ω₀ − ω)/ω), `history` (per-evaluation `value`, `ω₀`, `constraint`), `return_code`,
`evaluations`.
"""
struct CavityResult{N}
    p::Vector{Float64}
    ε::Array{ComplexF64, N}
    value::Float64
    resonance::Resonance
    Q::Float64
    constraint::Float64
    history::NamedTuple{(:value, :ω₀, :constraint), Tuple{Vector{Float64}, Vector{ComplexF64}, Vector{Float64}}}
    return_code::Symbol
    evaluations::Int
end

function Base.show(io::IO, r::CavityResult)
    print(
        io,
        "CavityResult(value=",
        round(r.value; sigdigits = 6),
        ", ω₀=",
        round(r.resonance.ω; sigdigits = 8),
        ", Q=",
        round(r.Q; sigdigits = 6),
        ", ",
        r.evaluations,
        " evals, ",
        r.return_code,
        ")",
    )
end

const _NLOPT_NAMES = Dict(
    :CCSAQ => :LD_CCSAQ,
    :MMA => :LD_MMA,
    :SLSQP => :LD_SLSQP,
    :LBFGS => :LD_LBFGS,
    :TNEWTON => :LD_TNEWTON_PRECOND_RESTART,
    :NLOPT_AUGLAG => :AUGLAG,
)
_nlopt_alg(s::Symbol) = get(_NLOPT_NAMES, s, s)

const _SUPPORTS_EQUALITY = (:AUGLAG, :SLSQP, :NLOPT_AUGLAG)
const _SUPPORTS_INEQUALITY = (:AUGLAG, :SLSQP, :NLOPT_AUGLAG, :CCSAQ, :MMA)
const _BOUND_CONSTRAINED = (:CCSAQ, :MMA, :LBFGS, :TNEWTON, :SLSQP)

# --------------------------------------------------------------------------------------
# Driver

"""
    optimize_cavity(problem, p0; objective=:resonant_ldos, constraint=:linewidth,
                    algorithm=:CCSAQ, mode=:purcell, maxeval=500, escape=true, kwargs...) -> CavityResult

Maximize `objective` over design variables `p ∈ [0,1]ⁿ` from `p0`, subject to the
frequency `constraint`. With the defaults this is the LDOS at the resonance, Re ω₀, with the
target ω kept within the resonance's linewidth.

**Default pipeline** (`escape=true`); every stage ends on a condition, not a count:

1. *Warm-up*: maximize log LDOS at ω until ω lies within some mode's linewidth,
   |Re ω₀ − ω| ≤ −Im ω₀. From a uniform or random start this usually holds at once.
2. *Main stage*: the problem itself (by default the LDOS at Re ω₀ under `:linewidth`, with
   `:CCSAQ` and `:purcell` mode selection) until it stalls: the second half of the stage
   brought under a quarter of its log-gain, or nothing (which also ends a stage stuck
   infeasible). The linewidth constraint tightens by itself as Q grows.
   *Binary step-up* (`binarize`, default for a `TanhProjection` design): when the main
   stage first stalls, the design switches to the exact step `SubpixelProjection(Inf)`
   (binary ε, differentiable through subpixel averaging at interfaces) and the main stage
   continues from there; every later stage is binary. This replaces a β schedule. A run
   whose budget ends before the first stall stays gray.
3. *Escapes*: from the best design, re-broaden (maximize the LDOS averaged over a broad
   band, `q_bandwidth = 30`, no constraint) until that stalls, then run the main stage
   again. Repeat while it improves; once an escape finds nothing better, resume from the
   best design with the rest of the budget.

The result is the best feasible design (after the step-up, the best binary one);
`history` and `evaluations` cover every stage.
Benchmarks against the paper's pipeline (Opt. Express 34(5), 7629): `benchmark/README.md`.
`escape=false` runs the main stage alone.

**Constraints** (`constraint`, see `CONSTRAINTS`): `:linewidth` (default), `:equality`,
`:above`, `:below`, `:none`.

**Algorithms** (`algorithm`):

- `:CCSAQ` (default under `:linewidth`), `:MMA` — direct; inequality constraints and bounds.
- `:AUGLAG` (default otherwise) — this package's augmented Lagrangian
  (Powell–Hestenes–Rockafellar, Conn–Gould–Toint penalty updates). Each subproblem is a
  bound-constrained maximization by `local_algorithm` ∈ `(:CCSAQ, :MMA, :LBFGS, :TNEWTON)`.
  Supports `:equality`, `:above`, `:below`; its stall check is a marginal-value rule at
  the outer steps.
- `:SLSQP` — direct, equality and inequality (dense quasi-Newton: small problems only).
- `:LBFGS`, `:TNEWTON` — direct, unconstrained (`constraint=:none`).
- `:NLOPT_AUGLAG` — NLopt's built-in augmented Lagrangian (kept for comparison).

**Augmented-Lagrangian keywords:** `penalty=10` (initial μ), `penalty_growth=10`,
`max_penalty=1e8`, `subproblem_maxeval=50`, `subproblem_ftol_rel=1e-6`,
`constraint_tol=1e-5` (on |c|; unused under `:linewidth`, whose tolerance is the linewidth),
`outer_ftol_rel=1e-7`.

**Common keywords:** `maxeval` (total evaluations), `logscale` (default: linear under
`:linewidth`, log otherwise), `ftol_rel`, `xtol_rel`, `verbose`,
`callback(evaluation, n)` after each new evaluation, `u0` (initial reference eigenvector),
`mode` (see `MODE_SELECTIONS`), `q_bandwidth` (for `objective=:averaged_ldos`).

**Stage control:** `leave(evaluation) -> Bool` is checked at every new feasible evaluation
of a direct run, `leave(value, n)` at every new evaluation with the best feasible value so
far (0 while none); `true` stops the run with return code `:LEFT`. The pipeline reports a
stage left this way as `:STALLED`.

A run whose linewidth reaches round-off level (Q ≳ 10¹³) stops with `:PRECISION_LIMIT`;
see [`PrecisionLimitError`](@ref).
"""
function optimize_cavity(c::CavityProblem, p0::AbstractVector; escape::Bool = true, kwargs...)
    escape || return _optimize_once(c, p0; kwargs...)
    _pipeline(c, p0; kwargs...)
end

# Stall rule for a stage: the augmented Lagrangian checks the marginal-value rule at its
# outer steps (each a whole subproblem); direct algorithms check the half-stage rule at
# every evaluation.
function _default_leave(kwargs)
    constraint = get(kwargs, :constraint, :linewidth)
    algorithm = get(kwargs, :algorithm, constraint == :linewidth ? :CCSAQ : :AUGLAG)
    algorithm == :AUGLAG ? _leave_rule() : _stall_rule()
end

function _optimize_once(
    c::CavityProblem,
    p0::AbstractVector;
    objective::Symbol = :resonant_ldos,
    constraint::Symbol = :linewidth,
    algorithm::Symbol = constraint == :linewidth ? :CCSAQ : :AUGLAG,
    local_algorithm::Symbol = :CCSAQ,
    logscale::Bool = constraint != :linewidth,
    mode::Symbol = _default_mode(constraint),
    maxeval::Integer = 500,
    ftol_rel::Real = 0,
    xtol_rel::Real = 0,
    constraint_tol::Real = 1e-5,
    penalty::Real = 10,
    penalty_growth::Real = 10,
    max_penalty::Real = 1e8,
    subproblem_maxeval::Integer = 50,
    subproblem_ftol_rel::Real = 1e-6,
    outer_ftol_rel::Real = 1e-7,
    leave = nothing,
    verbose::Bool = false,
    callback = nothing,
    u0 = nothing,
    q_bandwidth::Real = Inf,
    track::Bool = constraint != :none || !(objective in _DRIVEN_OBJECTIVES),
)
    constraint in CONSTRAINTS || throw(ArgumentError("constraint must be one of $CONSTRAINTS"))
    constraint == :linewidth &&
        algorithm == :AUGLAG &&
        throw(ArgumentError("constraint=:linewidth needs a direct algorithm such as :CCSAQ or :MMA"))
    n = length(c.design)
    length(p0) == n || throw(DimensionMismatch("p0 has length $(length(p0)), design has $n variables"))
    constraint == :equality &&
        !(algorithm in _SUPPORTS_EQUALITY) &&
        throw(
            ArgumentError(
                "$algorithm cannot handle an equality constraint; use algorithm=:AUGLAG, local_algorithm=:$algorithm",
            ),
        )
    constraint in (:above, :below) &&
        !(algorithm in _SUPPORTS_INEQUALITY) &&
        throw(
            ArgumentError(
                "$algorithm cannot handle inequality constraints; use algorithm=:AUGLAG, local_algorithm=:$algorithm",
            ),
        )
    algorithm == :AUGLAG &&
        !(local_algorithm in _BOUND_CONSTRAINED) &&
        throw(ArgumentError("local_algorithm must be one of $_BOUND_CONSTRAINED"))

    ev = CavityEvaluator(c; objective, logscale, track_resonance = track, mode, u0, q_bandwidth)
    p = collect(Float64, p0)
    if track && ev.u_ref === nothing
        set_reference!(ev, resonance(c.physics, permittivity(c.design, p), c.ω; x0 = c.source))
    end
    count = Ref(0)
    s = _constraint_sign(constraint)
    infeas(e) =
        constraint == :none ? 0.0 :
        constraint == :equality ? abs(e.constraint) :
        constraint == :linewidth ? max(abs(e.constraint) - e.linewidth, 0.0) : max(s * e.constraint, 0.0)
    feas_tol = constraint == :linewidth ? 0.0 : Float64(constraint_tol)   # the linewidth is its own tolerance
    best = Ref{Union{Nothing, Evaluation}}(nothing)     # fallback if precision runs out
    best_feasible = Ref{Union{Nothing, Evaluation}}(nothing)
    function observe(e)
        count[] += 1
        b = best[]
        best[] = b === nothing ? e : _better(b, e, infeas, _BEST_TOL_FACTOR * feas_tol)
        if infeas(e) <= feas_tol && (best_feasible[] === nothing || e.objective > best_feasible[].objective)
            best_feasible[] = e
        end
        verbose && @info "eval $(count[])" value = e.value ω₀ = (e.resonance === nothing ? missing : e.resonance.ω) c =
            e.constraint
        callback === nothing || callback(e, count[])
        nothing
    end

    p, ret = try
        _run!(
            ev,
            p,
            constraint,
            algorithm,
            local_algorithm,
            observe;
            maxeval,
            ftol_rel,
            xtol_rel,
            constraint_tol,
            penalty,
            penalty_growth,
            max_penalty,
            subproblem_maxeval,
            subproblem_ftol_rel,
            verbose,
            outer_ftol_rel,
            leave,
        )
    catch err
        cause = err isa CapturedException ? err.ex : err          # NLopt wraps callback errors
        (cause isa PrecisionLimitError && best[] !== nothing) || rethrow()
        @warn "stopping: $(sprint(showerror, cause)). Returning the best iterate so far."
        copy(best[].p), :PRECISION_LIMIT
    end

    final = evaluate!(ev, p)
    # stopped at an infeasible iterate (out of budget mid-step, or left): return the best feasible one
    if ret in (:MAXEVAL_REACHED, :LEFT, :FORCED_STOP) && infeas(final) > feas_tol && best_feasible[] !== nothing
        p = copy(best_feasible[].p)
        final = evaluate!(ev, p)
    end
    res = something(final.resonance, resonance(c.physics, final.ε, c.ω; x0 = c.source))
    hist = (value = ev.history_value, ω₀ = ev.history_ω, constraint = ev.history_constraint)
    CavityResult(
        p,
        reshape(final.ε, size(c.design.grid)),
        final.value,
        Resonance(res.ω, expand_field(c.physics, res.u), res.converged),   # on the full grid
        quality_factor(res),
        (real(res.ω) - c.ω) / c.ω,
        hist,
        ret,
        count[],
    )
end

# Escape by re-broadening (optimize_cavity, escape = true).
# When a run converges or stalls before `maxeval`, [`optimize_cavity`](@ref) spends the rest of
# the budget escaping the local optimum by **re-broadening**: from the best design so far,
# maximize the bandwidth-averaged LDOS (`q_bandwidth = 30`, no frequency constraint) until it
# converges, then re-run the original problem from there; repeat while it improves. Relaxing
# the resonance smooths the landscape (no eigensolve, no mode to track, no constraint): the
# continuation of [`bandwidth_continuation`](@ref), repeated at every stall, in the spirit of
# relaxation/continuation methods for resonant topology optimization.
#
# Measured (2D cavity, ε = 6 + 10⁻⁴i, 3 source placements × 4 random starts, 4500
# evaluations, res 30): see `src/README.md`. Fresh random restarts and perturbations were worse
# than re-broadening everywhere.
const _ESCAPE_Q_BANDWIDTH = 30

# When to leave a stage for an escape, checked at every feasible augmented-Lagrangian outer
# step: the marginal value theorem of optimal foraging (Charnov 1976) says leave a patch when
# its marginal yield drops to the average yield including the travel to the next one. Yield =
# gain in log(objective) per evaluation since the stage's first feasible step; the travel cost
# (an escape) is taken equal to the stage's own cost so far, which halves the average. Leaves
# both stalls and slow creeping (where a non-decreasing penalty never stalls).
function _leave_rule()
    first, last = Ref((NaN, 0)), Ref((NaN, 0))
    function leave(v, n)
        v > 0 || return false
        if isnan(first[][1])
            first[] = last[] = (v, n)
            return false
        end
        (v1, n1), (vl, nl) = first[], last[]
        last[] = (v, n)
        n > nl || return false
        log(v / vl) / (n - nl) < log(v / v1) / (2 * (n - n1))
    end
end
const _MIN_ESCAPE_EVALS = 50          # not worth starting an escape with less budget left

# Half-stage stall rule for direct algorithms, checked at every evaluation with the best
# feasible value so far (0 while none is feasible): leave once the stage has had at least
# _MIN_ESCAPE_EVALS evaluations and its second half brought less than a quarter of its total
# log-gain, or nothing at all (which also ends a stage stuck infeasible).
function _stall_rule()
    vals = Float64[]
    function leave(v, n)
        push!(vals, max(v, isempty(vals) ? v : vals[end]))
        k = length(vals)
        k >= _MIN_ESCAPE_EVALS || return false
        vals[end] <= vals[k ÷ 2] && return true
        v1 = vals[findfirst(>(0), vals)]
        log(vals[end] / vals[k ÷ 2]) < log(vals[end] / v1) / 4
    end
end

# Warm-up condition: the target lies within the half-width at half maximum of a mode.
_inside_linewidth(ω) = e -> e.resonance !== nothing && abs(real(e.resonance.ω) - ω) <= -imag(e.resonance.ω)

# Same problem with an exactly binary design: the step function (β = ∞), kept differentiable
# by subpixel averaging at interfaces.
function _binary(c::CavityProblem)
    P = c.design.projection
    η = P isa NoProjection ? 0.5 : P.η
    CavityProblem(c.physics, with_projection(c.design, SubpixelProjection(Inf; η)), c.source, c.ω, c.ldos_scale)
end

function _pipeline(
    c0::CavityProblem,
    p0::AbstractVector;
    maxeval::Integer = 500,
    binarize::Bool = c0.design.projection isa TanhProjection,
    kwargs...,
)
    c = c0
    constraint = get(kwargs, :constraint, :linewidth)
    objective = get(kwargs, :objective, :resonant_ldos)
    tol = get(kwargs, :constraint_tol, 1e-5)
    s = _constraint_sign(constraint)
    ok(x) =
        constraint == :none ? true :
        constraint == :linewidth ? abs(real(x.resonance.ω) - c.ω) <= -imag(x.resonance.ω) :
        constraint == :equality ? abs(x.constraint) <= _BEST_TOL_FACTOR * tol :
        s * x.constraint <= _BEST_TOL_FACTOR * tol
    better(x, b) = ok(x) && (!ok(b) || x.value > b.value)
    used = 0
    hv, hw, hc = Float64[], ComplexF64[], Float64[]
    function record!(x)
        append!(hv, x.history.value)
        append!(hw, x.history.ω₀)
        append!(hc, x.history.constraint)
        used += x.evaluations
        x
    end
    left() = maxeval - used
    cur = Ref{CavityProblem}(c0)   # becomes the binary problem at the step-up
    once(p, budget; kw...) = _optimize_once(cur[], p; kwargs..., maxeval = budget, kw...)

    # 1. warm-up: LDOS at ω until ω lies within some mode's linewidth (usually at once)
    p = p0
    if constraint != :none && !(objective in _DRIVEN_OBJECTIVES)
        w = record!(
            once(
                p,
                maxeval;
                objective = :fixed_frequency_ldos,
                logscale = true,
                constraint = :none,
                algorithm = :CCSAQ,
                mode = :nearest,
                track = true,
                leave = _inside_linewidth(c.ω),
            ),
        )
        p = w.p
    end
    # 2. the problem itself, until it stalls
    best = record!(once(p, left(); leave = _default_leave(kwargs)))
    # step-up to an exactly binary design when the main stage first stalls (no β schedule)
    if binarize && left() >= _MIN_ESCAPE_EVALS && best.return_code == :LEFT
        cur[] = _binary(c0)
        best = record!(once(best.p, left(); leave = _default_leave(kwargs), u0 = best.resonance.u))
    end
    # 3. escapes: re-broaden from the best design, then climb again; once an escape finds
    #    nothing better, resume from the best design with the rest of the budget
    # (nothing to escape at the round-off floor: more Q is not resolvable)
    while left() >= _MIN_ESCAPE_EVALS && best.return_code != :PRECISION_LIMIT
        b = record!(
            once(
                best.p,
                left();
                objective = :averaged_ldos,
                q_bandwidth = _ESCAPE_Q_BANDWIDTH,
                constraint = :none,
                algorithm = :CCSAQ,
                logscale = true,
                leave = _stall_rule(),
            ),
        )
        left() >= _MIN_ESCAPE_EVALS || break
        x = record!(once(b.p, left(); leave = _default_leave(kwargs)))
        if x.return_code == :PRECISION_LIMIT
            better(x, best) && (best = x)
            break
        end
        if !better(x, best)
            left() >= _MIN_ESCAPE_EVALS || break
            x = record!(once(best.p, left(); u0 = best.resonance.u))
            better(x, best) && (best = x)
            break
        end
        best = x
    end
    code = left() < _MIN_ESCAPE_EVALS ? :MAXEVAL_REACHED : best.return_code == :LEFT ? :STALLED : best.return_code
    hist = (value = hv, ω₀ = hw, constraint = hc)
    CavityResult(best.p, best.ε, best.value, best.resonance, best.Q, best.constraint, hist, code, used)
end

# Dispatch to the augmented Lagrangian or a direct NLopt solve.
function _run!(
    ev,
    p,
    constraint,
    algorithm,
    local_algorithm,
    observe;
    maxeval,
    ftol_rel,
    xtol_rel,
    constraint_tol,
    penalty,
    penalty_growth,
    max_penalty,
    subproblem_maxeval,
    subproblem_ftol_rel,
    verbose,
    outer_ftol_rel,
    leave = nothing,
)
    if algorithm == :AUGLAG
        _auglag!(
            ev,
            p,
            constraint,
            local_algorithm,
            observe;
            maxeval,
            ftol_rel,
            xtol_rel,
            constraint_tol,
            penalty,
            penalty_growth,
            max_penalty,
            subproblem_maxeval,
            subproblem_ftol_rel,
            verbose,
            outer_ftol_rel,
            leave,
        )
    else
        _direct!(
            ev,
            p,
            constraint,
            algorithm,
            local_algorithm,
            observe;
            maxeval,
            ftol_rel,
            xtol_rel,
            constraint_tol,
            subproblem_ftol_rel,
            leave,
        )
    end
end

# sign so that the NLopt / PHR convention g(p) ≤ 0 holds for inequality constraints
_constraint_sign(constraint) = constraint == :above ? -1.0 : 1.0

function _new_opt(alg::Symbol, n; maxeval, ftol_rel, xtol_rel)
    opt = Opt(_nlopt_alg(alg), n)
    opt.lower_bounds = 0.0
    opt.upper_bounds = 1.0
    opt.maxeval = maxeval
    opt.ftol_rel = ftol_rel
    opt.xtol_rel = xtol_rel
    opt
end

function _direct!(
    ev,
    p,
    constraint,
    algorithm,
    local_algorithm,
    observe;
    maxeval,
    ftol_rel,
    xtol_rel,
    constraint_tol,
    subproblem_ftol_rel,
    leave = nothing,
)
    n = length(p)
    left = Ref(false)
    nev = Ref(0)
    vbest = Ref(-Inf)    # value rules see the best feasible value so far (CCSA trial points need not improve)
    opt = _new_opt(algorithm, n; maxeval, ftol_rel, xtol_rel)
    if algorithm == :NLOPT_AUGLAG
        opt.local_optimizer = _new_opt(local_algorithm, n; maxeval = 0, ftol_rel = subproblem_ftol_rel, xtol_rel = 0)
    end
    seen = Ref{Any}(nothing)
    feasible(e) =
        constraint == :none || (
            constraint == :linewidth ? abs(e.constraint) <= e.linewidth :
            constraint == :equality ? abs(e.constraint) <= constraint_tol : s * e.constraint <= constraint_tol
        )
    s = _constraint_sign(constraint)
    function fobj(x, grad)
        e = evaluate!(ev, x)
        if e !== seen[]
            observe(e)
            seen[] = e
            nev[] += 1
            feasible(e) && (vbest[] = max(vbest[], e.value))
            stop =
                leave === nothing ? false :
                applicable(leave, e) ? feasible(e) && leave(e) : leave(max(vbest[], 0.0), nev[])
            if stop
                left[] = true
                NLopt.force_stop!(opt)
            end
        end
        isempty(grad) || (grad .= e.objective_gradient)
        e.objective
    end
    function fcon(x, grad)
        e = evaluate!(ev, x)
        isempty(grad) || (grad .= s .* e.constraint_gradient)
        s * e.constraint
    end
    opt.max_objective = fobj
    if constraint == :equality
        equality_constraint!(opt, fcon, constraint_tol)
    elseif constraint in (:above, :below)
        inequality_constraint!(opt, fcon, constraint_tol)
    elseif constraint == :linewidth     # target inside the resonance's linewidth: |Re ω₀ − ω| ≤ −Im ω₀
        function side(x, g, σ)
            e = evaluate!(ev, x)
            isempty(g) || (g .= σ .* e.constraint_gradient .- e.linewidth_gradient)
            σ * e.constraint - e.linewidth
        end
        inequality_constraint!(opt, (x, g) -> side(x, g, 1.0), 0.0)
        inequality_constraint!(opt, (x, g) -> side(x, g, -1.0), 0.0)
    end
    _, pbest, ret = NLopt.optimize(opt, p)
    pbest, left[] ? :LEFT : ret
end

# Augmented Lagrangian for   max f(p)  s.t.  h(p) = 0  or  g(p) ≤ 0,   p ∈ [0,1]ⁿ
#   Φ(p) = f − λh − (μ/2)h²                         (equality)
#   Φ(p) = f − (1/2μ)[max(0, ν + μg)² − ν²]          (inequality)
function _auglag!(
    ev,
    p,
    constraint,
    local_algorithm,
    observe;
    maxeval,
    ftol_rel,
    xtol_rel,
    constraint_tol,
    penalty,
    penalty_growth,
    max_penalty,
    subproblem_maxeval,
    subproblem_ftol_rel,
    verbose,
    outer_ftol_rel,
    leave = nothing,
)
    n = length(p)
    eq = constraint == :equality
    s = _constraint_sign(constraint)
    λ = 0.0                 # multiplier (ν ≥ 0 for inequalities)
    μ = Float64(penalty)
    used = 0
    seen = Ref{Any}(nothing)
    infeas(e) = constraint == :none ? 0.0 : eq ? abs(e.constraint) : max(s * e.constraint, 0.0)
    e = evaluate!(ev, p)
    observe(e)
    seen[] = e
    used += 1
    prev_infeas = infeas(e)
    # Least-squares (first-order KKT) multiplier estimate at the start, over the free
    # variables: λ = ∇f·∇c / |∇c|². From a cold start it is harmless; from a warm, nearly
    # feasible start it stops the first subproblem from trading the constraint away for
    # objective (measured: same result as a 100× stiffer initial penalty, without the knob).
    if eq
        free = (p .> 0) .& (p .< 1)
        any(free) || (free .= true)
        gc = e.constraint_gradient[free]
        λ = dot(e.objective_gradient[free], gc) / max(dot(gc, gc), floatmin())
    end
    ret = :MAXEVAL_REACHED
    f_prev = e.objective
    prev_c = e.constraint
    while used < maxeval
        λk, μk = λ, μ
        function Φ(x, grad)
            ex = evaluate!(ev, x)
            ex === seen[] || (observe(ex); seen[] = ex; used += 1)
            f = ex.objective
            isempty(grad) || (grad .= ex.objective_gradient)
            constraint == :none && return f
            if eq
                h = ex.constraint
                isempty(grad) || (grad .-= (λk + μk * h) .* ex.constraint_gradient)
                return f - λk * h - μk / 2 * h^2
            else
                g = s * ex.constraint
                t = max(0.0, λk + μk * g)
                isempty(grad) || (grad .-= t .* s .* ex.constraint_gradient)
                return f - (t^2 - λk^2) / (2μk)
            end
        end
        opt = _new_opt(
            local_algorithm,
            n;
            maxeval = min(subproblem_maxeval, maxeval - used),
            ftol_rel = subproblem_ftol_rel,
            xtol_rel,
        )
        opt.max_objective = Φ
        _, p, _ = NLopt.optimize(opt, p)
        e = evaluate!(ev, p)
        # refresh the mode reference for the next subproblem
        e.resonance === nothing || set_reference!(ev, e.resonance)
        e = evaluate!(ev, p)
        ex_infeas = infeas(e)
        flipped = eq && sign(e.constraint) != sign(prev_c) && prev_c != 0
        if eq
            λ += μ * e.constraint
        elseif constraint != :none
            λ = max(0.0, λ + μ * s * e.constraint)
        end
        # Adaptive penalty: grow it while the infeasibility does not drop 4×; lower it when
        # the run is feasible and the constraint changes sign, i.e. the multiplier update
        # overshoots. A monotone penalty ends at the cap with λ flip-flopping and the design
        # frozen (measured: 2–5× lower LDOS on three 2D placements; bounding λ, as ALGENCAN
        # does, made no difference).
        if ex_infeas > 0.25 * prev_infeas && ex_infeas > constraint_tol
            μ = min(μ * penalty_growth, max_penalty)
        elseif flipped && ex_infeas <= constraint_tol
            μ = max(μ / penalty_growth, Float64(penalty))
        end
        prev_c = e.constraint
        verbose && @info "AL outer step" evaluations = used value = e.value c = e.constraint λ μ
        converged_f = abs(e.objective - f_prev) <= max(ftol_rel, outer_ftol_rel) * abs(e.objective)
        prev_infeas, f_prev = ex_infeas, e.objective
        if ex_infeas <= constraint_tol && converged_f
            ret = :FTOL_REACHED
            break
        end
        # At the penalty cap the multiplier update overshoots (λ flips sign every step) and
        # the design barely moves: stop instead of burning the budget (measured: 0.1% gain
        # over 3700 further evaluations).
        if ex_infeas <= constraint_tol && μ >= max_penalty && max(ftol_rel, outer_ftol_rel) > 0
            ret = :STALLED
            break
        end
        if leave !== nothing && ex_infeas <= constraint_tol && leave(e.value, used)
            ret = :LEFT
            break
        end
    end
    p, ret
end

# Better of two iterates (used to pick a fallback at the precision limit): (nearly) feasible
# beats infeasible, then larger f (or smaller infeasibility when both are infeasible). "Nearly" is a band of
# _BEST_TOL_FACTOR × constraint_tol, so that an early, exactly feasible but poor design does
# not beat a strong one that is a hair off frequency (fix those with a short final AL run).
const _BEST_TOL_FACTOR = 100
function _better(a::Evaluation, b::Evaluation, infeas, ctol)
    ca, cb = infeas(a), infeas(b)
    fa, fb = ca <= ctol, cb <= ctol
    fa != fb && return fb ? b : a
    fa ? (b.objective > a.objective ? b : a) : (cb < ca ? b : a)
end

"""
    bandwidth_continuation(problem, p0; q_bandwidth=30, maxeval=1500, kwargs...)
        -> Vector{CavityResult}

Escape poor local optima by **bandwidth continuation** (after Liang & Johnson, Opt. Express
21, 30812 (2013)), in two stages and without a schedule:

1. Maximize the [`averaged_ldos`](@ref) at the target ω over a broad window
   (`q_bandwidth`). The window averages the sharp resonance peaks, which cause most local
   optima, into a smooth landscape, and the optimum there is a resonator topology. No
   eigensolve or frequency constraint is needed.
2. Run [`optimize_cavity`](@ref) with its defaults (`:resonant_ldos`, equality constraint
   Re ω₀ = ω) from that design, so that Q grows past the window and the frequency is pinned.

Each stage ends when it converges. The first stage may use at most half of `maxeval`, and the
second gets the rest. The augmented Lagrangian starts from the least-squares multiplier, so
the warm start does not need a stiff initial penalty. `kwargs` are forwarded to both stages
(for example `local_algorithm`, `logscale`). The first stage sets `objective`, `q_bandwidth`
and `constraint` itself. Returns both results, the final design last.

Measured (2D, 3λ × 3λ, ε ≤ 6, emitter at the centre, 8 random starts, 1500 evaluations
each): the geometric mean of the final LDOS was 1.8e6 with `q_bandwidth = 30`, against
1.0e6 for 10, 2e3 for 3, 1.5e6 for the old four-stage schedule and 1e3 for the plain
constrained optimization. Narrowing the window gradually adds nothing: the broad stage
already finds the resonator. The continuation **does not help when the source is outside the
design region**. There the averaged LDOS is bounded by about 2 at `q_bandwidth = 30`
([`ldos_bound`](@ref)), so the broad stage builds a low-Q reflector. For lossy materials, start
from `ldos_bound(problem).info.design` instead. See `src/README.md`.
"""
function bandwidth_continuation(
    c::CavityProblem,
    p0::AbstractVector;
    q_bandwidth::Real = 30,
    maxeval::Integer = 1500,
    kwargs...,
)
    isfinite(q_bandwidth) && q_bandwidth > 0 || throw(ArgumentError("q_bandwidth must be positive and finite"))
    broad = optimize_cavity(
        c,
        p0;
        kwargs...,
        escape = false,
        objective = :averaged_ldos,
        q_bandwidth,
        constraint = :none,
        maxeval = maxeval ÷ 2,
    )
    rest = maxeval - broad.evaluations
    rest > 0 || return [broad]
    [broad, optimize_cavity(c, broad.p; kwargs..., maxeval = rest)]
end

"""
    successive_refinement(problem_for_width, p0, widths; kwargs...) -> Vector{CavityResult}

Grow the design region in stages (the "successive refinement" of the paper): for each
width `w` in `widths`, `problem_for_width(w)` must return a `CavityProblem`; the previous
stage's permittivity seeds the next through [`density_from_permittivity`](@ref) and its
eigenvector becomes the next mode reference. `p0` is the first stage's starting density.
Keyword arguments are forwarded to [`optimize_cavity`](@ref).
"""
function successive_refinement(problem_for_width, p0::AbstractVector, widths; kwargs...)
    results = CavityResult[]
    p = p0
    for (k, w) in enumerate(widths)
        c = problem_for_width(w)
        u0 = nothing
        if k > 1
            p = density_from_permittivity(c.design, results[end].ε)
            u0 = results[end].resonance.u
        end
        push!(results, optimize_cavity(c, p; u0, kwargs...))
    end
    results
end

"""
    optimize_multistart(problem, starts; kwargs...) -> Vector{CavityResult}

Run [`optimize_cavity`](@ref) from every starting design in `starts` (a vector of design
vectors) in parallel on Julia threads (start Julia with `-t N`). Each task owns its own
evaluator and factorization, so runs are independent and the result is identical to running
them sequentially. Results are returned in the order of `starts`; pick the best with
`argmax(r -> r.value, results)`.

Topology optimization is non-convex, so several starts are usually worth more than a longer
single run. With many threads, consider `LinearAlgebra.BLAS.set_num_threads(1)` to avoid
oversubscription (the sparse LU calls BLAS for its dense fronts).
"""
function optimize_multistart(c::CavityProblem, starts::AbstractVector{<:AbstractVector}; kwargs...)
    tasks = [Threads.@spawn optimize_cavity(c, p0; kwargs...) for p0 in starts]
    CavityResult[fetch(t) for t in tasks]
end
