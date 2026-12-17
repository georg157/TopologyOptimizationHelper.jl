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

# --------------------------------------------------------------------------------------
# Bound-constrained L-BFGS with a known stiff direction and a strong-Wolfe line search

"""
    lbfgs_box(f, p0; maxeval, memory=10, stiff=() -> nothing, leave=(v, n) -> false)
        -> (p, f(p), evaluations, code)

Maximize `f(p, g) -> value` (gradient written into `g`) over `p ∈ [0,1]ⁿ`.

* **Quasi-Newton model of −f**: L-BFGS (`memory` pairs) on the free variables, with the
  initial Hessian `B₀ = σI + a ddᵀ` when `stiff()` returns `(d, a)` for the current point.
  One stiff direction known in closed form (for a resonance, the detuning gradient) is then
  part of the model from the first step instead of being learned by overshooting; σ comes
  from the latest secant pair with the stiff part removed. `B₀⁻¹` is applied by Woodbury.
* **Line search**: strong Wolfe (Nocedal & Wright, Alg. 3.5–3.6) on the projected path
  `clamp(p + t d, 0, 1)`, constants 10⁻⁴ and 0.9: each step reaches near the 1D optimum and
  every secant pair carries positive curvature. Steps may grow beyond the quasi-Newton step.
* **Manifold** (optional): `retract(p)` maps every trial point onto a constraint surface
  and `f` returns its gradient tangent to it (Riemannian L-BFGS, vector transport by
  projection). `cost()` counts work other than calls to `f` (for example factorizations
  in the retraction) against `maxeval`.
* **Stops**: `leave(best value, evaluations)` returns true (`:LEFT`), the budget (`:MAXEVAL_REACHED`),
  a zero projected gradient (`:SUCCESS`), or a line search that fails twice in a row, the
  second time from a cleared memory (`:FAILURE`).

Returns the best point seen.
"""
function lbfgs_box(
    f,
    p0::AbstractVector;
    maxeval::Integer,
    memory::Integer = 10,
    stiff = () -> nothing,
    leave = (v, n) -> false,
    retract = identity,
    cost = nothing,
)
    n = length(p0)
    nev, best, stop = Ref(0), Ref((-Inf, clamp.(collect(Float64, p0), 0.0, 1.0))), Ref(false)
    more() = nev[] < maxeval && !stop[]
    # minimize φ = −f; each trial carries the stiff data of its own point
    c0 = cost === nothing ? 0 : cost()
    function trial(z)
        z = retract(z)
        g = zeros(n)
        v = f(z, g)
        nev[] = cost === nothing ? nev[] + 1 : cost() - c0
        isfinite(v) && v > best[][1] && (best[] = (v, copy(z)))
        stop[] = stop[] || leave(exp(best[][1]), nev[])
        (z = z, φ = -v, g = -g, stiff = stiff())
    end
    cur = trial(best[][2])
    S, Y = Vector{Vector{Float64}}(), Vector{Vector{Float64}}()
    γ = NaN
    cleared = false
    code = :MAXEVAL_REACHED
    while more()
        x, gx = cur.z, cur.g
        free = .!(((x .<= 0) .& (gx .> 0)) .| ((x .>= 1) .& (gx .< 0)))
        q = gx .* free
        norm(q) == 0 && (code = :SUCCESS; break)
        d, a = something(cur.stiff, (zeros(n), 0.0))
        u = sqrt(a) .* d .* free
        isfinite(γ) || (γ = 0.01 / maximum(abs, q))          # first step: largest change 0.01
        αs = zeros(length(S))
        for i in length(S):-1:1
            s, y = S[i] .* free, Y[i] .* free
            αs[i] = dot(s, q) / dot(y, s)
            q .-= αs[i] .* y
        end
        q .= γ .* (q .- u .* (dot(u, q) / (1 / γ + dot(u, u))))   # (σI + uuᵀ)⁻¹ q, σ = 1/γ
        for i in eachindex(S)
            s, y = S[i] .* free, Y[i] .* free
            q .+= (αs[i] - dot(y, q) / dot(y, s)) .* s
        end
        dir = -q
        dot(gx, dir) < 0 || (empty!(S); empty!(Y); dir = -(gx .* free))
        ok, new = _wolfe(trial, cur, dir, more)
        if !ok
            more() || break
            cleared && (code = :FAILURE; break)
            cleared = true
            empty!(S)
            empty!(Y)
            γ = NaN
            continue
        end
        cleared = false
        s, y = new.z .- x, new.g .- gx
        if dot(s, y) > 1e-12 * norm(s) * norm(y)
            push!(S, s)
            push!(Y, y)
            length(S) > memory && (popfirst!(S); popfirst!(Y))
            dn, an = something(new.stiff, (zeros(n), 0.0))
            yr = y .- (an * dot(dn, s)) .* dn                     # curvature the stiff term does not explain
            γ = dot(s, yr) > 0 ? dot(s, yr) / dot(yr, yr) : dot(s, y) / dot(y, y)
        end
        cur = new
    end
    stop[] && (code = :LEFT)
    best[][2], best[][1], nev[], code
end

# Strong-Wolfe line search for φ along the projected path z(t) = clamp(x + t d, 0, 1)
# (Nocedal & Wright, Alg. 3.5 with the zoom of Alg. 3.6, cubic interpolation safeguarded to
# the middle 80% of the bracket). Sufficient decrease is measured on the actual displacement;
# the slope at t counts only the coordinates still moving.
function _wolfe(trial, x0, d, more; c1 = 1e-4, c2 = 0.9)
    x = x0.z
    s0 = dot(x0.g, d)
    reach = [d[i] > 0 ? (1 - x[i]) / d[i] : d[i] < 0 ? -x[i] / d[i] : Inf for i in eachindex(d)]
    tmax = max(maximum(filter(isfinite, reach); init = 1.0), 1.0)
    at(t) = begin
        r = trial(clamp.(x .+ t .* d, 0.0, 1.0))
        moving = [d[i] > 0 ? r.z[i] < 1 : d[i] < 0 ? r.z[i] > 0 : false for i in eachindex(d)]
        merge(r, (t = t, s = dot(r.g, d .* moving)))
    end
    armijo(r) = isfinite(r.φ) && r.φ <= x0.φ + c1 * dot(x0.g, r.z .- x)
    curvature(r) = abs(r.s) <= -c2 * s0
    function zoom(lo, hi)
        for _ in 1:30
            more() || break
            a, b = minmax(lo.t, hi.t)
            w = b - a
            d1 = lo.s + hi.s - 3 * (lo.φ - hi.φ) / (lo.t - hi.t)
            disc = d1^2 - lo.s * hi.s
            tc =
                disc >= 0 && isfinite(disc) ?
                hi.t -
                (hi.t - lo.t) * (hi.s + sign(hi.t - lo.t) * sqrt(disc) - d1) /
                (hi.s - lo.s + 2sign(hi.t - lo.t) * sqrt(disc)) : NaN
            r = at(isfinite(tc) ? clamp(tc, a + 0.1w, b - 0.1w) : (a + b) / 2)
            if !armijo(r) || r.φ >= lo.φ
                hi = r
            else
                curvature(r) && return true, r
                r.s * (hi.t - lo.t) >= 0 && (hi = lo)
                lo = r
            end
        end
        lo.t > 0, lo
    end
    prev = merge(x0, (t = 0.0, s = s0))
    t = min(1.0, tmax)
    for i in 1:60
        more() || return prev.t > 0, prev
        r = at(t)
        (!armijo(r) || (i > 1 && r.φ >= prev.φ)) && return zoom(prev, r)
        curvature(r) && return true, r
        r.s >= 0 && return zoom(r, prev)
        t >= tmax && return true, r
        prev, t = r, min(2t, tmax)
    end
    prev.t > 0, prev
end
