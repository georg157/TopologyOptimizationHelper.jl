# Optimization algorithm: bound-constrained L-BFGS with a known stiff direction.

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
    # sufficient decrease, and strict decrease even where clamping makes the predicted change
    # gᵀ(z − x) nonnegative: accepted points always improve, so no point is revisited
    # (proofs/README.md, Theorem 2)
    armijo(r) = isfinite(r.φ) && r.φ <= x0.φ + c1 * dot(x0.g, r.z .- x) && r.φ < x0.φ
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
