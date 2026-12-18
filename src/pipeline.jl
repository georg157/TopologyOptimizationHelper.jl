# The optimizers: optimize_grey (gray designs) and optimize_binary (its binary wrapper).

# --------------------------------------------------------------------------------------
# Results

"""
    CavityResult

Fields: `p` (design variables), `ε` (permittivity, `size(grid)`), `value` (LDOS
enhancement at Re ω₀), `resonance` (the [`Resonance`](@ref) nearest the pole), `Q`, `constraint`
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
# Stages

# When to leave a stage, checked at every evaluation on the ridge: the marginal value theorem
# of optimal foraging (Charnov 1976) says leave a patch when its marginal yield drops to the
# average yield including the travel to the next one. Yield = gain in log LDOS per
# factorization since the stage's first check; the travel cost (the next stage) is taken
# equal to the stage's own cost so far, which halves the average. Leaves both stalls and slow
# creeping.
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

# Same problem with an exactly binary design: the step function (β = ∞), kept differentiable
# by subpixel averaging at interfaces.
function _binary(c::CavityProblem)
    P = c.design.projection
    η = P isa NoProjection ? 0.5 : P.η
    CavityProblem(c.physics, with_projection(c.design, SubpixelProjection(Inf; η)), c.source, c.ω, c.ldos_scale)
end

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
    used = Ref(0)
    function run(o, p, leave)
        # past double-precision Q the value is unresolvable: −∞ makes the line search back off
        f(z, g) =
            try
                o(z, g)
            catch e
                e isa PrecisionLimitError || rethrow()
                -Inf
            end
        pb, fb, n, code = lbfgs_box(
            f,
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
    x = run(up, p0, (v, n) -> abs(real(up.pole) - c.ω) <= -imag(up.pole))
    best = x
    if used[] < maxeval
        # the ridge starts where the climb stopped: hand over its factorization (one object,
        # refactorized in place, so `up` forgets its point)
        on.factorization, on.last, up.last = up.factorization, up.last, nothing
        y = run(on, x.p, (v, n) -> leave(v, used[] + n))
        y.f > x.f && (best = y)
    end
    hist = (value = [up.history.value; on.history.value], ω₀ = [up.history.ω₀; on.history.ω₀])
    # report with the objective that last factorized the best point, if one did
    o = on.last !== nothing && on.last[1] == best.p ? on : up
    _grey_result(c, best.p, o, (hist..., constraint = (real.(hist.ω₀) .- c.ω) ./ c.ω), best.code, used[])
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
    used = Ref(0)
    hv, hw = Float64[], ComplexF64[]
    function stage(prob, p, leave)
        r = optimize_grey(prob, p; maxeval = maxeval - used[], leave, verbose)
        used[] += r.evaluations
        append!(hv, r.history.value)
        append!(hw, r.history.ω₀)
        verbose && println(
            prob === cb ? "binary" : "gray",
            " stage: L = ",
            r.value,
            ", Q = ",
            r.Q,
            ", ",
            used[],
            " factorizations",
        )
        r
    end
    # a design counts only with its resonance within its linewidth of ω
    score(r) = (abs(real(r.resonance.ω) - c.ω) <= -imag(r.resonance.ω), r.value)
    g = stage(c, p0, _leave_rule())
    best =
        used[] < maxeval ? stage(cb, g.p, _leave_rule()) :
        _grey_result(cb, g.p, PoleObjective(cb), g.history, g.return_code, used[])
    while used[] < maxeval
        g = stage(c, best.p, _leave_rule())
        used[] < maxeval || break
        b = stage(cb, g.p, _leave_rule())
        score(b) > score(best) || break
        best = b
    end
    if used[] < maxeval
        b = stage(cb, best.p, (v, n) -> false)
        score(b) > score(best) && (best = b)
    end
    hist = (value = hv, ω₀ = hw, constraint = (real.(hw) .- c.ω) ./ c.ω)
    code = used[] >= maxeval ? :MAXEVAL_REACHED : best.return_code
    CavityResult(best.p, best.ε, best.value, best.resonance, best.Q, best.constraint, hist, code, used[])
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
