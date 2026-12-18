# The optimization driver: optimize_cavity, its stage pipeline and continuation helpers.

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

# --------------------------------------------------------------------------------------
# Gray optimizer: a pole-matched climb, then the ridge δ = 0, L-BFGS throughout

"""
    optimize_grey(problem, p0; maxeval=1000, leave, verbose=false) -> CavityResult

Maximize the LDOS of a resonance at the target ω over gray designs `p ∈ [0,1]ⁿ`, with one
factorization per evaluation and no eigensolve until the end.

1. **Climb** with [`lbfgs_box`](@ref) on the pole-matched objective ([`PoleObjective`](@ref)),
   log LDOS at `ω + i|ω̂₀ − ω|`, with the detuning gradient as the known stiff direction,
   until ω lies within the pole's linewidth (`|δ| ≤ Γ`), or L-BFGS converges.
2. **Ridge**: then follow the ridge δ = 0 until L-BFGS converges or the budget is spent.
   Each trial point is pulled back onto it by Newton's method on δ ([`retract`](@ref)), and
   the gradient is taken tangent to it. At high Q the ridge is narrower than any useful step
   (its width in `p` is about `Γ/|∇δ|`), so straight steps fall off it while steps along it
   stay long.

`maxeval` counts factorizations. Every stage ends on a condition; `leave(L, n)`, checked
on the ridge at every evaluation with the best LDOS so far and the factorizations used,
ends the run early (as [`optimize_binary`](@ref) does). The result is reported with its exact resonance
(one eigensolve near ω̂₀) and the LDOS at Re ω₀; `history` holds the objective's LDOS and
ω̂₀ per evaluation.
"""
function optimize_grey(
    c::CavityProblem,
    p0::AbstractVector;
    maxeval::Integer = 1000,
    leave = (v, n) -> false,
    verbose::Bool = false,
)
    up, on = PoleObjective(c), PoleObjective(c; pinned = true)
    used = 0
    function run(o, p, leave)
        pb, fb, n, code = lbfgs_box(
            o,
            p;
            maxeval = maxeval - used,
            stiff = () -> o.stiff,
            leave = leave,
            retract = o.pinned ? (z -> retract(o, z)) : identity,
            cost = () -> o.factorizations,
        )
        used += n
        verbose && println(
            o === up ? "climb" : "ridge",
            ": ",
            n,
            " factorizations, ",
            code,
            ", L = ",
            exp(fb),
            ", ω̂ = ",
            o.pole,
        )
        (p = pb, f = fb, code = code)
    end
    # the ridge exists once the target lies within the pole's linewidth, |δ| ≤ Γ
    x = run(up, p0, (v, n) -> abs(real(up.pole) - c.ω) <= -imag(up.pole))
    best = x
    if used < maxeval
        y = run(on, x.p, (v, n) -> leave(v, used + n))
        y.f > x.f && (best = y)
    end
    hist = (value = [up.history.value; on.history.value], ω₀ = [up.history.ω₀; on.history.ω₀])
    _grey_result(c, best.p, up, (hist..., constraint = (real.(hist.ω₀) .- c.ω) ./ c.ω), best.code, used)
end

"""
    optimize_binary(problem, p0; maxeval=3000, verbose=false) -> CavityResult

Maximize the LDOS of a resonance at ω over **binary** designs, by cycling between the gray
design of `problem` (e.g. a `TanhProjection`) and its exactly binary version (the step
`SubpixelProjection(Inf)`, kept differentiable by subpixel averaging at interfaces), with
[`optimize_grey`](@ref) in both. No β schedule and no fixed stage lengths:

1. **Gray stage** from the current design, then a **binary stage** from where it stopped.
   Once on the ridge (resonance at ω), each stage leaves by the marginal value theorem
   (Charnov 1976): once its marginal gain in log LDOS per factorization falls below half
   its average gain so far.
2. If the binary stage beat the best binary design (one resonant within its linewidth of ω
   beats any that is not), go back to 1 from it: the gray stage
   can move material continuously again where the binary one is stuck.
3. Once a cycle brings no improvement, a last binary stage from the best binary design runs
   to the end of the budget.

The design must be filtered (`filter_radius > 0`), so that interfaces can move.
`maxeval` counts factorizations over all stages (a last retraction may run a few past it).
The result is the best binary design
(its `ε` is exactly two-valued away from interfaces), with its exact resonance; `history`
spans every stage.
"""
function optimize_binary(c::CavityProblem, p0::AbstractVector; maxeval::Integer = 3000, verbose::Bool = false)
    c.design.W == I && throw(
        ArgumentError(
            "optimize_binary needs a filtered design (filter_radius > 0): the binary map of unfiltered pixels has no gradient",
        ),
    )
    cb = _binary(c)
    used = 0
    hv, hw = Float64[], ComplexF64[]
    function stage(prob, p, leave)
        r = optimize_grey(prob, p; maxeval = maxeval - used, leave, verbose)
        used += r.evaluations
        append!(hv, r.history.value)
        append!(hw, r.history.ω₀)
        verbose && println(
            prob === cb ? "binary" : "gray",
            " stage: L = ",
            r.value,
            ", Q = ",
            r.Q,
            ", ",
            used,
            " factorizations",
        )
        r
    end
    # a design counts only with its resonance within its linewidth of ω
    score(r) = (abs(real(r.resonance.ω) - c.ω) <= -imag(r.resonance.ω), r.value)
    g = stage(c, p0, _leave_rule())
    best =
        used < maxeval ? stage(cb, g.p, _leave_rule()) :
        _grey_result(cb, g.p, PoleObjective(cb), g.history, g.return_code, used)
    while used < maxeval
        g = stage(c, best.p, _leave_rule())
        used < maxeval || break
        b = stage(cb, g.p, _leave_rule())
        score(b) > score(best) || break
        best = b
    end
    if used < maxeval
        b = stage(cb, best.p, (v, n) -> false)
        score(b) > score(best) && (best = b)
    end
    hist = (value = hv, ω₀ = hw, constraint = (real.(hw) .- c.ω) ./ c.ω)
    code = used >= maxeval ? :MAXEVAL_REACHED : best.return_code
    CavityResult(best.p, best.ε, best.value, best.resonance, best.Q, best.constraint, hist, code, used)
end

# The design with its exact resonance: the eigenvalue nearest the pole estimate.
function _grey_result(c, p, up, hist, code, used)
    ε = permittivity(c.design, p)
    g = zeros(length(p))
    up(p, g)
    r = resonance(c.physics, ε, up.pole; x0 = c.source)
    L = ldos(c.physics, ε, real(r.ω), c.source) / c.ldos_scale
    code = used >= length(hist.value) && code in (:LEFT, :FAILURE) ? :STALLED : code
    r = Resonance(r.ω, expand_field(c.physics, r.u), r.converged)   # on the full grid
    CavityResult(
        collect(Float64, p),
        reshape(ε, size(c.design.grid)),
        L,
        r,
        quality_factor(r),
        (real(r.ω) - c.ω) / c.ω,
        hist,
        code,
        used,
    )
end
