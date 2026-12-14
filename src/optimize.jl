# Cavity optimization: objectives, the frequency constraint, and NLopt drivers.

"""
    CavityProblem(physics, design, source, ω; normalize=true)

Everything needed to evaluate a cavity design:
`physics` (an [`AbstractResonanceProblem`](@ref)), a [`DesignRegion`](@ref), the source
vector `b`, and the target frequency `ω`. With `normalize=true` LDOS values are reported
as enhancements over the vacuum LDOS of the same source.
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
    scale = normalize ? vacuum_ldos(physics, ω, b) : 1.0
    CavityProblem(physics, design, b, Float64(ω), scale)
end

"""
    CavityProblem(grid, design, source, ω; kwargs...)

Convenience constructor using [`ScalarHelmholtz`](@ref) with the PML evaluated at `ω`.
"""
CavityProblem(g::Grid, design::DesignRegion, b, ω::Real; kw...) =
    CavityProblem(ScalarHelmholtz(g; ω_pml = ω), design, b, ω; kw...)

# --------------------------------------------------------------------------------------
# --------------------------------------------------------------------------------------
# Objectives, constraints, mode selection

"""
Objective choices (`objective=` keyword of [`optimize_cavity`](@ref)):

- `:ldos` — LDOS at the fixed target frequency ω.
- `:resonant_ldos` — LDOS evaluated at the real part of the selected resonance, Re ω₀
  (the "modified LDOS" of the paper).
- `:modal_ldos` — single-mode (Purcell Q/V) approximation of `:resonant_ldos` computed from
  the eigenpair alone ([`modal_ldos`](@ref)): well conditioned at any Q, but only
  meaningful (positive) once one mode dominates, and rough near mode crossings.
- `:q` — quality factor of the selected resonance.

With `logscale=true` the logarithm of the objective is maximized (recommended: the LDOS
spans many orders of magnitude during an optimization).
"""
const OBJECTIVES = (:ldos, :resonant_ldos, :modal_ldos, :q)

"""
Constraint choices (`constraint=` keyword); all are normalized as c = (Re ω₀ − ω)/ω:

- `:none`
- `:equality` — Re ω₀ = ω (default)
- `:above` — Re ω₀ ≥ ω  (paper-v1 default, `sgn=1`)
- `:below` — Re ω₀ ≤ ω  (paper-v1 `sgn=-1`)
"""
const CONSTRAINTS = (:none, :equality, :above, :below)

"""
Mode selection (`mode=` keyword). Both rules are *functions of the design alone* while an
(inner) optimization runs, as conservative optimizers (CCSA/MMA) and line searches require:

- `:nearest` — the resonance whose ω₀² is nearest the target ω² (paper-v1 behavior).
- `:overlap` — among the few resonances nearest the *reference* frequency, the
  one with the largest overlap with the *reference* eigenvector. The reference is frozen
  during each augmented-Lagrangian subproblem and refreshed between subproblems, so the
  same physical mode is followed across mode crossings and large frequency excursions.
"""
const MODE_SELECTIONS = (:nearest, :overlap)

# Default: overlap tracking, except for direct equality-constrained solves (SLSQP), where
# the reference can never be refreshed and the nearest mode is the feasible one anyway.
_default_mode(algorithm, constraint) = algorithm != :AUGLAG && constraint == :equality ? :nearest : :overlap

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
end

"""
    CavityEvaluator(problem; objective=:resonant_ldos, logscale=false, mode=:overlap,
                    track_resonance=true)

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
    last::Union{Nothing, Evaluation}
    u_ref::Union{Nothing, Vector{ComplexF64}}
    ω_ref::Float64
    history_value::Vector{Float64}
    history_ω::Vector{ComplexF64}
    history_constraint::Vector{Float64}
    factorization::Any                 # last LU, reused for its symbolic analysis
    solver_stats::Dict{Symbol, Int}
    phases::Vector{Pair{Int, Symbol}}  # (first evaluation index => objective) per phase
end

function CavityEvaluator(
    c::CavityProblem;
    objective::Symbol = :resonant_ldos,
    logscale::Bool = false,
    track_resonance::Bool = true,
    mode::Symbol = :overlap,
    u0 = nothing,
)
    objective in OBJECTIVES || throw(ArgumentError("objective must be one of $OBJECTIVES"))
    mode in MODE_SELECTIONS || throw(ArgumentError("mode must be one of $MODE_SELECTIONS"))
    CavityEvaluator(
        c,
        objective,
        logscale,
        track_resonance || objective != :ldos,
        mode,
        nothing,
        u0 === nothing ? nothing : ComplexF64.(vec(u0)),
        c.ω,
        Float64[],
        ComplexF64[],
        Float64[],
        nothing,
        Dict(:evaluations => 0, :direct => 0, :gmres => 0, :refactor => 0),
        [1 => objective],
    )
end

# Change the objective between (never during) optimizer subproblems.
function _set_objective!(ev::CavityEvaluator, objective::Symbol)
    objective == ev.objective && return ev
    ev.objective = objective
    ev.last = nothing
    push!(ev.phases, (length(ev.history_value) + 1) => objective)
    ev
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

# Shift of the single factorization per design: the target ω (`:nearest`, or when no
# resonance is needed), else the frozen reference frequency (`:overlap`).
_shift(ev::CavityEvaluator) =
    ev.track_resonance && ev.mode == :overlap && ev.u_ref !== nothing ? ev.ω_ref : ev.problem.ω

function _select_resonance(ev::CavityEvaluator, ε, S::ShiftedSolver)
    c = ev.problem
    if ev.mode == :nearest || ev.u_ref === nothing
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

    value, gε = if ev.objective == :ldos
        L, g, _, _ = ldos_gradient(prob, ε, ω, b; solver = S)
        L / c.ldos_scale, g ./ c.ldos_scale
    elseif ev.objective == :resonant_ldos
        L, g, dLdω, _ = ldos_gradient(prob, ε, real(res.ω), b; solver = S)
        L / c.ldos_scale, (g .+ dLdω .* gω₀) ./ c.ldos_scale
    elseif ev.objective == :modal_ldos
        # the eigenvector enters directly: polish it beyond the Arnoldi tolerance
        rm = refine_resonance(prob, ε, res::Resonance, S.F)
        L, g, _, fallback = modal_ldos_gradient(prob, ε, rm, b; F = S.F, σ = S.σ)
        fallback && (S.stats[:refactor] += 1)
        L / c.ldos_scale, g ./ c.ldos_scale
    else # :q — Q = Re ω₀ / (−2 Im ω₀);  δRe ω₀ = Re(g δε), δIm ω₀ = Re(−i g δε)
        ω₀ = res.ω
        quality_factor(ω₀), gω₀ ./ (-2imag(ω₀)) .+ (real(ω₀) / (2imag(ω₀)^2)) .* (-im .* gω₀)
    end

    if !isfinite(value) || (ev.logscale && value <= 0)
        throw(PrecisionLimitError(value, res === nothing ? NaN : quality_factor(res)))
    end
    f, gf = ev.logscale ? (log(value), gε ./ value) : (value, gε)
    gp = design_vjp(design, p, gf)
    cval, gc = res === nothing ? (NaN, Float64[]) : ((real(res.ω) - ω) / ω, design_vjp(design, p, gω₀) ./ ω)

    e = Evaluation(copy(p), ε, f, gp, value, res, cval, gc)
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
`evaluations`, `phases` (`evaluation index => objective` for each stretch of the history,
more than one entry only when `escape` switched objectives).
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
    phases::Vector{Pair{Int, Symbol}}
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
    optimize_cavity(problem, p0; objective=:resonant_ldos, constraint=:equality,
                    algorithm=:AUGLAG, local_algorithm=:CCSAQ, logscale=true,
                    mode=(auto), maxeval=500, kwargs...) -> CavityResult

Maximize `objective` over design variables `p ∈ [0,1]ⁿ` from `p0`, subject to the
frequency `constraint`.

**Algorithms** (`algorithm`):

- `:AUGLAG` (default) — this package's augmented Lagrangian (Powell–Hestenes–Rockafellar,
  with Conn–Gould–Toint penalty updates). Each subproblem is a bound-constrained
  maximization solved by `local_algorithm` ∈ `(:CCSAQ, :MMA, :LBFGS, :TNEWTON)`. The
  mode reference is refreshed between subproblems. Supports all constraints.
- `:CCSAQ`, `:MMA` — direct, inequality constraints only.
- `:SLSQP` — direct, equality and inequality (dense quasi-Newton: small problems only).
- `:LBFGS`, `:TNEWTON` — direct, unconstrained (`constraint=:none`).
- `:NLOPT_AUGLAG` — NLopt's built-in augmented Lagrangian (no penalty control; kept for
  comparison).

**Augmented-Lagrangian keywords:** `penalty=10` (initial μ), `penalty_growth=10`,
`max_penalty=1e8`, `subproblem_maxeval=50`, `subproblem_ftol_rel=1e-6`,
`constraint_tol=1e-5` (on |c|).

**Stall escape** (`escape=:modal`, AUGLAG with `:resonant_ldos` only): when the true
objective gains less than `stall_tol` (log-ratio when `logscale`) over `escape_patience=3`
outer iterations, or bounces up and down, the next `escape_subproblems=2` subproblems
maximize the modal Q/V instead (well conditioned at any Q, blind to the background), then
the run returns to the true objective. At most `max_escapes=3`, never without the budget to
finish on the true objective, and the best feasible true-objective iterate is returned. The outer loop stops when |c| ≤ `constraint_tol` and the
objective changed by less than `max(ftol_rel, outer_ftol_rel=1e-7)` (relative) over one
outer iteration; set `outer_ftol_rel=0` to always use the full `maxeval` budget.

**Common keywords:** `maxeval` (total evaluations), `ftol_rel`, `xtol_rel`,
`verbose`, `callback(evaluation, n)` after each new evaluation, `u0` (initial reference
eigenvector), `mode` (see `MODE_SELECTIONS`; defaults to `:overlap`, or `:nearest` for a
direct equality-constrained solve).
"""
function optimize_cavity(
    c::CavityProblem,
    p0::AbstractVector;
    objective::Symbol = :resonant_ldos,
    constraint::Symbol = :equality,
    algorithm::Symbol = :AUGLAG,
    local_algorithm::Symbol = :CCSAQ,
    logscale::Bool = true,
    mode::Symbol = _default_mode(algorithm, constraint),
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
    verbose::Bool = false,
    callback = nothing,
    u0 = nothing,
    escape::Symbol = :none,
    escape_patience::Integer = 3,
    escape_subproblems::Integer = 2,
    max_escapes::Integer = 3,
    stall_tol::Real = 0.01,
)
    constraint in CONSTRAINTS || throw(ArgumentError("constraint must be one of $CONSTRAINTS"))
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
    escape in (:none, :modal) || throw(ArgumentError("escape must be :none or :modal"))
    escape == :modal &&
        (algorithm != :AUGLAG || objective != :resonant_ldos) &&
        throw(ArgumentError("escape=:modal needs algorithm=:AUGLAG and objective=:resonant_ldos"))

    track = constraint != :none || objective != :ldos
    ev = CavityEvaluator(c; objective, logscale, track_resonance = track, mode, u0)
    p = collect(Float64, p0)
    if track && ev.u_ref === nothing
        set_reference!(ev, resonance(c.physics, permittivity(c.design, p), c.ω; x0 = c.source))
    end
    count = Ref(0)
    primary = ev.objective
    s = _constraint_sign(constraint)
    infeas(e) = constraint == :none ? 0.0 : constraint == :equality ? abs(e.constraint) : max(s * e.constraint, 0.0)
    # best iterates for the true objective: strictly feasible (escape) / within a band (fallback)
    best = Ref{Union{Nothing, Evaluation}}(nothing)
    best_band = Ref{Union{Nothing, Evaluation}}(nothing)
    function observe(e)
        count[] += 1
        if ev.objective == primary
            b, bb = best[], best_band[]
            best[] = b === nothing ? e : _better(b, e, infeas, constraint_tol)
            best_band[] = bb === nothing ? e : _better(bb, e, infeas, _BEST_TOL_FACTOR * constraint_tol)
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
            escape,
            escape_patience,
            escape_subproblems,
            max_escapes,
            stall_tol,
        )
    catch err
        cause = err isa CapturedException ? err.ex : err          # NLopt wraps callback errors
        (cause isa PrecisionLimitError && best_band[] !== nothing) || rethrow()
        @warn "stopping: $(sprint(showerror, cause)). Returning the best iterate so far."
        _set_objective!(ev, primary)
        copy(best_band[].p), :PRECISION_LIMIT
    end
    # after objective switching, return the best true-objective iterate
    b = best[]
    if escape == :modal && ret != :PRECISION_LIMIT && b !== nothing
        p = _better(b, evaluate!(ev, p), infeas, constraint_tol).p
    end

    final = evaluate!(ev, p)
    res = something(final.resonance, resonance(c.physics, final.ε, c.ω; x0 = c.source))
    hist = (value = ev.history_value, ω₀ = ev.history_ω, constraint = ev.history_constraint)
    CavityResult(
        p,
        reshape(final.ε, size(c.design.grid)),
        final.value,
        res,
        quality_factor(res),
        (real(res.ω) - c.ω) / c.ω,
        hist,
        ret,
        count[],
        copy(ev.phases),
    )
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
    escape,
    escape_patience,
    escape_subproblems,
    max_escapes,
    stall_tol,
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
            escape,
            escape_patience,
            escape_subproblems,
            max_escapes,
            stall_tol,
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
)
    n = length(p)
    opt = _new_opt(algorithm, n; maxeval, ftol_rel, xtol_rel)
    if algorithm == :NLOPT_AUGLAG
        opt.local_optimizer = _new_opt(local_algorithm, n; maxeval = 0, ftol_rel = subproblem_ftol_rel, xtol_rel = 0)
    end
    seen = Ref{Any}(nothing)
    function fobj(x, grad)
        e = evaluate!(ev, x)
        e === seen[] || (observe(e); seen[] = e)
        isempty(grad) || (grad .= e.objective_gradient)
        e.objective
    end
    s = _constraint_sign(constraint)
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
    end
    _, pbest, ret = NLopt.optimize(opt, p)
    pbest, ret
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
    escape = :none,
    escape_patience = 3,
    escape_subproblems = 2,
    max_escapes = 3,
    stall_tol = 0.01,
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
    ret = :MAXEVAL_REACHED
    f_prev = e.objective
    primary = ev.objective
    # escape bookkeeping (primary-objective outer iterates only)
    hist_f, hist_c = Float64[e.objective], Float64[prev_infeas]
    escapes, escape_left = 0, 0
    gain(a, b) = ev.logscale ? b - a : (b - a) / max(abs(a), eps())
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
        if eq
            λ += μ * e.constraint
        elseif constraint != :none
            λ = max(0.0, λ + μ * s * e.constraint)
        end
        if ex_infeas > 0.25 * prev_infeas && ex_infeas > constraint_tol
            μ = min(μ * penalty_growth, max_penalty)
        end
        verbose && @info "AL outer step" evaluations = used value = e.value c = e.constraint λ μ
        converged_f = abs(e.objective - f_prev) <= max(ftol_rel, outer_ftol_rel) * abs(e.objective)
        prev_infeas, f_prev = ex_infeas, e.objective
        if escape_left > 0                                  # in an escape phase
            escape_left -= 1
            if escape_left == 0                             # back to the true objective
                _set_objective!(ev, primary)
                e = evaluate!(ev, p)
                f_prev = e.objective
                empty!(hist_f), empty!(hist_c)
                push!(hist_f, e.objective), push!(hist_c, ex_infeas)
                verbose && @info "escape: back to $primary" value = e.value
            end
            continue
        end
        push!(hist_f, e.objective), push!(hist_c, ex_infeas)
        if ex_infeas <= constraint_tol && converged_f
            ret = :FTOL_REACHED
            break
        end
        if escape == :modal &&
           escapes < max_escapes &&
           maxeval - used >= (escape_subproblems + 2) * subproblem_maxeval &&
           _stalled(hist_f, hist_c, escape_patience, stall_tol, constraint_tol, gain)
            _set_objective!(ev, :modal_ldos)
            em = evaluate!(ev, p)
            if em.value > 0                                 # a single mode dominates
                escapes += 1
                escape_left = escape_subproblems
                f_prev = em.objective
                verbose && @info "escape $escapes: stall/bounce detected, switching to modal Q/V" value = em.value
            else
                _set_objective!(ev, primary)
            end
        end
    end
    escape_left > 0 && _set_objective!(ev, primary)
    p, ret
end

# Stalled: the objective gained < `tol` over the last `k` outer iterations while the
# constraint is not still improving fast. Bouncing: four sign changes in a row of Δf.
function _stalled(hf, hc, k, tol, ctol, gain)
    m = length(hf)
    m > k || return false
    flat = gain(hf[m - k], maximum(@view hf[(m - k + 1):m])) < tol
    c_stuck = hc[m] <= ctol || hc[m] >= 0.5 * hc[m - k]
    stalled = flat && c_stuck
    bouncing = m >= 5 && all(i -> sign(hf[i] - hf[i - 1]) == -sign(hf[i - 1] - hf[i - 2]) != 0, (m - 2):m)
    stalled || bouncing
end

# Better of two iterates for the true objective: (nearly) feasible beats infeasible, then
# larger f (or smaller infeasibility when both are infeasible). "Nearly" is a band of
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
