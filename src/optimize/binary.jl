# Binary designs: gray -> sharper -> exactly binary, each stage a run of the gray optimizer.

# When to leave a stage. Checked at every evaluation on the ridge, with the best LDOS `v` so far,
# the factorizations `n` used and whether the design is `resonant` (see `_resonant`):
# 1. Not before a resonance exists. Until then progress comes in bursts (a plateau, then the
#    mode forms), and a slow stretch says nothing. Once one stage has found a resonance
#    (`found`, shared by the stages of a run), this holds for the rest of the run.
# 2. Then, once progress has slowed: the gain in log L per factorization over the stage's second
#    half is below half the stage's average, i.e. the second half ran three times slower than
#    the first. Each half must hold at least two evaluations, so one rejected step cannot end
#    a stage.
function _leave_rule(found = Ref(false))
    hist = Tuple{Float64, Int}[]
    function leave(v, n, resonant)
        found[] = found[] || resonant
        (found[] && v > 0) || return false
        isempty(hist) || n > hist[end][2] || return false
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
    CavityProblem(c.physics, design, c.source, c.ω, c.ldos_scale, c.condensed)
end
_binary(c::CavityProblem) = _sharpened(c, Inf)
_sharpness(P::AbstractProjection) = P.β
_sharpness(::NoProjection) = 1.0      # the tanh projection of β = 1 is close to the identity

"""
    optimize_binary(problem, p0; maxeval=3000, verbose=false) -> CavityResult

Maximize the LDOS of a resonance at ω over **binary** designs. Each pass goes from the gray
design of `problem` (e.g. a `TanhProjection`) to the exactly binary one (the step
`SubpixelProjection(Inf)`, kept differentiable by subpixel averaging at interfaces), with
[`optimize_gray`](@ref) at every sharpness β. No β schedule and no fixed stage lengths:

1. **Gray stage** at the problem's own β.
2. **Ramp**: β doubles, which halves what is left of 1/β, and a stage runs at the new β. After
   each one the exactly binary design is tried: pulled back onto Re ω̂₀ = ω, does the resonance
   survive β = ∞? It does if it keeps half its LDOS, what a detuning of one linewidth costs.
   If not, β doubles again.
3. **Binary stage** (β = ∞), given at least as many pole solves as everything before it.
4. If that gave the best binary design so far (one resonant within its linewidth of ω beats any
   that is not), the next pass starts from it: a gray stage can move material continuously
   again where the binary one is stuck. Otherwise the rest of the budget goes to a binary stage
   from the best design.

A stage leaves once progress has slowed: its second half gained log LDOS three times
more slowly per pole solve than its first. No stage leaves before the run has found a
resonance (a pole that outlives one light transit of the design region, Q > ωnD/2):
before that, progress comes in bursts, a plateau and then the mode forms.

The design must be filtered (`filter_radius > 0`), so that interfaces can move.
`maxeval` counts pole solves over all stages (a last retraction may run a few past it).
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
    c = condense(c)
    binary = _binary(c)
    used = Ref(0)
    hv, hw = Float64[], ComplexF64[]
    found = Ref(false)           # a resonance has formed: stages may leave from then on
    function stage(prob, p, leave)
        r = _climb_and_ridge(prob, p; maxeval = maxeval - used[], leave, verbose)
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
    # gray → ramp → binary; without a binary stage if the budget ends first
    function pass(p)
        β = _sharpness(c.design.projection)
        r = stage(c, p, _leave_rule(found))
        while used[] < maxeval
            β *= 2
            r = stage(_sharpened(c, β), r.p, _leave_rule(found))
            used[] < maxeval || break
            o = PoleObjective(binary; pinned = true)
            q = retract(o, r.p)
            f = _value(o, q, zeros(length(q)))
            used[] += o.factorizations
            if _on_ridge(o.pole, c.ω) && f >= r.f - log(2) && used[] < maxeval
                before, slowed = used[], _leave_rule(found)
                return stage(binary, q, (v, n, resonant) -> slowed(v, n, resonant) && n >= before), true
            end
        end
        r, false
    end
    score(r) = (_on_ridge(r.pole, c.ω), r.f)
    if isinf(_sharpness(c.design.projection))      # binary from the start
        best = stage(binary, p0, never)
    else
        best, binarized = pass(p0)
        if !binarized        # the budget ended in the ramp: at least put its binary version on target
            o = PoleObjective(binary; pinned = true)
            best = (; best..., p = retract(o, best.p))
            used[] += o.factorizations
        end
        while binarized && used[] < maxeval
            r, binarized = pass(best.p)
            if binarized && score(r) > score(best)
                best = r
            elseif used[] < maxeval
                r, binarized = stage(binary, best.p, never), false
                score(r) > score(best) && (best = r)
            end
        end
    end
    _report(binary, best.p, (value = hv, ω₀ = hw), used[] >= maxeval ? :MAXEVAL_REACHED : best.code, used[])
end
