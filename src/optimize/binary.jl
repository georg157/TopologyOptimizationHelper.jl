# Binary designs: gray -> sharper -> exactly binary, each stage a run of the gray optimizer.

# When to leave a stage. Checked at every evaluation on the ridge, with the best LDOS `v` so far,
# the factorizations `n` used and whether the design is `resonant` (see `_resonant`):
# 1. Not before the stage has seen a resonance. Until then progress comes in bursts (a plateau, then the
#    mode forms), and a slow stretch says nothing.
# 2. Then, once progress has slowed: the gain in log L per factorization over the stage's second
#    half is below half the stage's average, i.e. the second half ran three times slower than
#    the first. Each half must hold at least two evaluations, so one rejected step cannot end
#    a stage.
function _leave_rule()
    hist = Tuple{Float64, Int}[]
    function leave(v, n, resonant)
        (isempty(hist) ? resonant && v > 0 : n > hist[end][2]) || return false
        push!(hist, (v, n))
        v1, n1 = hist[1]
        n - n1 >= 4 || return false
        vm, nm = hist[findlast(h -> 2h[2] <= n1 + n, hist)]
        log(v / vm) / (n - nm) < log(v / v1) / (2 * (n - n1))
    end
end

# Same problem with a sharper projection, subpixel-smoothed so that it stays differentiable up to
# β = ∞, the step function: an exactly binary design.
function _sharpened(c::CavityProblem, β)
    P = c.design.projection
    η = P isa NoProjection ? 0.5 : P.η
    design = with_projection(c.design, SubpixelProjection(β; η))
    CavityProblem(c.physics, design, c.source, c.ω, c.ldos_scale, c.near_field, c.condensed)
end
_binary(c::CavityProblem) = _sharpened(c, Inf)
_sharpness(P::AbstractProjection) = P.β
_sharpness(::NoProjection) = 1.0      # the tanh projection of β = 1 is close to the identity

# Each pass goes from the gray design of the problem to the exactly binary one (`SubpixelProjection(Inf)`), with
# `optimize_gray` at every sharpness β. No β schedule and no fixed stage lengths:
# 1. Gray stage at the problem's own β.
# 2. Ramp: β doubles, which halves what is left of 1/β, and a stage runs at the new β. After each one the exactly binary
#    design is tried: pulled back onto Re ω̂₀ = ω, does the resonance survive β = ∞? It does if it keeps half its LDOS,
#    what a detuning of one half-width costs. If not, β doubles again.
# 3. Binary stage (β = ∞), given at least as many pole solves as everything before it.
# 4. If that gave the best binary design so far (one resonant within its half-width of ω beats any that is not), the next
#    pass starts from it: a gray stage can move material continuously again where the binary one is stuck. Otherwise the
#    rest of the budget goes to a binary stage from the best design. A pass that the budget cuts short counts too, by the
#    binary version of its last design.
# A stage leaves once its second half gained log LDOS three times more slowly per pole solve than its first. No stage
# leaves before it has seen a resonance (a pole that outlives one light transit of the design region, Q > ωnD/2):
# before that, progress comes in bursts, a plateau and then the mode forms.
"""
    optimize_binary(problem, p0; maxeval=3000, verbose=false) -> CavityResult

Maximizes the LDOS over binary designs, starting from `p0`. The result has exactly two materials, except on pixels
cut by an interface.

- `p0`: `length(design)` numbers between 0 and 1. The result depends on the start, so try several.
- `maxeval`: budget in pole solves, each one matrix factorization. The last step may exceed it by a few.
- `verbose`: print progress.

The design needs a filter (`filter_radius > 0`).
"""
function optimize_binary(
    @nospecialize(c::CavityProblem),
    p0::AbstractVector;
    maxeval::Integer = 3000,
    verbose::Bool = false,
)
    c.design.F == I && throw(
        ArgumentError(
            "optimize_binary needs a filtered design (filter_radius > 0): the binary map of unfiltered pixels has no gradient",
        ),
    )
    c = condense(c)
    binary = _binary(c)
    used = Ref(0)
    F = nothing                  # the last factorization: every stage has the same matrix pattern
    hv, hw = Float64[], ComplexF64[]
    function stage(prob, p, leave)
        r = _climb_and_ridge(prob, p, leave; maxeval = maxeval - used[], verbose, factorization = F)
        F = r.factorization
        used[] += r.used
        append!(hv, r.history.value)
        append!(hw, r.history.ω₀)
        verbose && println(
            "stage β = ",
            _sharpness(prob.design.projection),
            ": L = ",
            exp(r.f),
            ", ω̂ = ",
            r.pole,
            ", ",
            used[],
            " pole solves",
        )
        r
    end
    never(v, n, resonant) = false
    # the exactly binary version of p, pulled back onto Re ω̂₀ = ω
    function binarize(p)
        o = PoleObjective(binary; pinned = true, factorization = F)
        q = retract(o, p)
        f = _value(o, q, zeros(length(q)))
        F = o.factorization
        used[] += o.factorizations
        (p = q, f, pole = o.pole)
    end
    # gray → ramp → binary, and whether the budget sufficed for the binary stage
    function pass(p)
        β = _sharpness(c.design.projection)
        r = stage(c, p, _leave_rule())
        while used[] < maxeval
            β *= 2
            r = stage(_sharpened(c, β), r.p, _leave_rule())
            used[] < maxeval || break
            b = binarize(r.p)
            if _on_ridge(b.pole, c.ω) && b.f >= r.f - log(2) && used[] < maxeval
                before, slowed = used[], _leave_rule()
                return stage(binary, b.p, (v, n, resonant) -> slowed(v, n, resonant) && n >= before), true
            end
        end
        (; r..., binarize(r.p)...), false
    end
    score(r) = (_on_ridge(r.pole, c.ω), r.f)
    if isinf(_sharpness(c.design.projection))      # binary from the start
        best = stage(binary, p0, never)
    else
        best, finished = pass(p0)
        while finished && used[] < maxeval
            r, finished = pass(best.p)
            if score(r) > score(best)
                best = r
            elseif used[] < maxeval
                r, finished = stage(binary, best.p, never), false
                score(r) > score(best) && (best = r)
            end
        end
    end
    # stages leave by their own rule, not the user's: with budget left, the run ended because no stage improved the design
    code = used[] >= maxeval ? :MAXEVAL_REACHED : best.code == :LEFT ? :STALLED : best.code
    _report(binary, best.p, (value = hv, ω₀ = hw), code, used[], best.pole)
end
