# Gray designs: climb to a resonance on target, then follow the ridge.

"""
    optimize_gray(problem, p0; maxeval=1000, leave, verbose=false) -> CavityResult

Maximize the LDOS of a resonance at the target ω over gray designs `p ∈ [0,1]ⁿ`, with no
eigensolve until the end.

1. **Climb** with [`lbfgs_box`](@ref) on the pole-matched objective ([`PoleObjective`](@ref)),
   log LDOS at `ω + i|ω̂₀ − ω|`, with the detuning gradient as the known stiff direction,
   until the pole is a resonance of the structure (narrower than the design region's
   transit linewidth, see [`PoleObjective`](@ref)) and ω lies within its linewidth
   (`|δ| ≤ Γ`), or L-BFGS converges.
2. **Ridge**: then follow the ridge δ = 0 until L-BFGS converges or the budget is spent.
   Each trial point is pulled back onto it by Newton's method on δ ([`retract`](@ref)), and
   the gradient is taken tangent to it. At high Q the ridge is narrower than any useful step
   (its width in `p` is about `Γ/|∇δ|`), so straight steps fall off it while steps along it
   stay long.

`maxeval` counts pole solves (one per design tried, retractions included). Every stage ends on
a condition; `leave(L, n, resonant)`, checked on the ridge at every evaluation with the best LDOS so far, the factorizations used and
whether the source's pole is a resonance (it outlives one light transit of the design region),
ends the run early (as [`optimize_binary`](@ref) does). The result is reported with its exact resonance
(one eigensolve near ω̂₀) and the LDOS at Re ω₀; `history` holds the objective's LDOS and
ω̂₀ per evaluation.
"""
function optimize_gray(
    c::CavityProblem,
    p0::AbstractVector;
    maxeval::Integer = 1000,
    leave = (v, n, resonant) -> false,
    verbose::Bool = false,
)
    c = condense(c)
    r = _climb_and_ridge(c, p0; maxeval, leave, verbose)
    _report(c, r.p, r.history, r.code, r.used)
end

# Whether ω lies within the pole's linewidth, |δ| ≤ Γ
_on_ridge(pole, ω) = abs(real(pole) - ω) <= -imag(pole)

# The objective, but −∞ past double-precision Q, where its value is unresolvable: the line search
# then backs off
_value(o, p, g) =
    try
        o(p, g)
    catch e
        e isa PrecisionLimitError || rethrow()
        -Inf
    end

# One stage: (best p, its objective f = log L and pole ω̂₀, history, code, pole solves used)
function _climb_and_ridge(c, p0; maxeval, leave, verbose)
    up, on = PoleObjective(c), PoleObjective(c; pinned = true)
    used = Ref(0)
    function run(o, p, leave)
        pb, fb, n, code = lbfgs_box(
            (z, g) -> _value(o, z, g),
            p;
            maxeval = maxeval - used[],
            stiff = () -> o.stiff,
            leave = leave,
            retract = o.pinned ? (z -> retract(o, z)) : identity,
            cost = () -> o.factorizations,
        )
        used[] += n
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
    x = run(up, p0, (v, n) -> _resonant(up) && _on_ridge(up.pole, c.ω))
    best = x
    if used[] < maxeval
        # the ridge starts where the climb stopped, on its factorization (then no longer `up`'s)
        on.factorization, on.last, up.last = up.factorization, up.last, nothing
        y = run(on, x.p, (v, n) -> leave(v, used[] + n, _resonant(on)))
        y.f > x.f && (best = y)
    end
    history = (value = [up.history.value; on.history.value], ω₀ = [up.history.ω₀; on.history.ω₀])
    # evaluate the best point with the objective that last factorized it, if one did
    o = on.last !== nothing && on.last[1] == best.p ? on : up
    f = o(best.p, zeros(length(best.p)))
    code = used[] >= length(history.value) && best.code in (:LEFT, :FAILURE) ? :STALLED : best.code
    (p = best.p, f, pole = o.pole, history, code, used = used[])
end
