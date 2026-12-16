# Optimization algorithms: dispatch to NLopt (direct) or the augmented Lagrangian.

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
