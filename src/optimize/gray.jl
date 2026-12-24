# Gray designs: climb to a resonance on target, then follow the ridge.

# 1. Climb with `lbfgs_box` on the pole-matched objective (`PoleObjective`), log LDOS at ω + i|ω̂₀ − ω|,
#    until the pole is a resonance of the structure (narrower than the design
#    region's transit half-width) and ω lies within its half-width (|δ| ≤ Γ), or L-BFGS converges.
# 2. Ridge: then follow the ridge δ = 0 until L-BFGS converges or the budget is spent. Each trial point is pulled back onto
#    it by Newton's method on δ (`retract`), and the gradient is taken tangent to it. At high Q the ridge is narrower than
#    any useful step (its width in p is about Γ/|∇δ|), so straight steps fall off it while steps along it stay long.
# maxeval counts one pole solve per design evaluated, plus the Newton steps of the retraction. `leave` is called at every
# evaluation on the ridge. No eigensolve until the end: the result is reported with its exact resonance (one eigensolve near
# ω̂₀) and the LDOS at Re ω₀.
"""
    optimize_gray(problem, p0; maxeval=1000, leave, verbose=false) -> CavityResult

Maximizes the LDOS over gray designs, at the projection given in the design, starting from `p0`.

- `p0`: `length(design)` numbers between 0 and 1.
- `maxeval`: budget in pole solves, each one matrix factorization.
- `leave`: function `leave(L, n, resonant) -> Bool` that can end the run early. It receives the best LDOS, the pole
  solves used, and whether a resonance has formed.
- `verbose`: print progress.
"""
function optimize_gray(
    c::CavityProblem,
    p0::AbstractVector;
    maxeval::Integer = 1000,
    leave = (v, n, resonant) -> false,
    verbose::Bool = false,
)
    c = condense(c)
    r = _climb_and_ridge(c, p0, leave; maxeval, verbose)
    _report(c, r.p, r.history, r.code, r.used, r.pole)
end

# Whether ω lies within the pole's half-width, |δ| ≤ Γ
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

# One stage: (best p, its objective f = log L and pole ω̂₀, history, code, pole solves used, last factorization)
function _climb_and_ridge(
    @nospecialize(c::CavityProblem),
    p0,
    @nospecialize(leave);
    maxeval,
    verbose,
    factorization = nothing,
)
    up, on = PoleObjective(c; factorization), PoleObjective(c; pinned = true)
    used = Ref(0)
    function run(o, p, leave)
        pb, fb, n, why = lbfgs_box(
            (z, g) -> _value(o, z, g),
            p;
            maxeval = maxeval - used[],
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
            why,
            ", L = ",
            exp(fb),
            ", ω̂ = ",
            o.pole,
        )
        k = argmax([o.history.value; -Inf])      # `best` is the first evaluation with this value
        (p = pb, f = fb, pole = isfinite(fb) ? o.history.ω₀[k] : complex(NaN, NaN), code = why)
    end
    # the ridge exists once the target lies within the pole's half-width, |δ| ≤ Γ
    x = run(up, p0, (v, n) -> _resonant(up) && _on_ridge(up.pole, c.ω))
    best = last = x
    if used[] < maxeval
        # the ridge starts where the climb stopped, on its factorization (then no longer `up`'s)
        on.factorization, on.last, up.last = up.factorization, up.last, nothing
        y = run(on, x.p, (v, n) -> leave(v, used[] + n, _resonant(on)))
        last = y
        y.f > x.f && (best = y)
    end
    history = (value = [up.history.value; on.history.value], ω₀ = [up.history.ω₀; on.history.ω₀])
    isfinite(best.f) || throw(PrecisionLimitError(best.f, NaN))      # no design had a resolvable LDOS
    # why the run ended, whichever part found the best design; a climb that left for the ridge had no budget to go on
    code = last === x && x.code == :LEFT ? :MAXEVAL_REACHED : last.code == :FAILURE ? :STALLED : last.code
    (;
        best.p,
        best.f,
        best.pole,
        history,
        code,
        used = used[],
        factorization = something(on.factorization, up.factorization),
    )
end
