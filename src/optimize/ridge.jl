# Staying on target: the ridge Re ω̂₀ = ω.

"""
    retract(o::PoleObjective, p; tol=0.1) -> p′

Newton's method on the detuning δ(p) = Re ω̂₀ − ω along its own gradient, restricted to the
pixels free to move (a pixel the step would push past a bound is held at it, so the step
stays an exact Newton step): the nearest point of the ridge δ = 0 (to `tol` half-widths).
Each step costs one factorization and the three pole solves; the evaluation at the returned
point reuses the last of them. Where only the mass depends on the design (2D scalar, 3D), the first step
takes the pole from an estimate instead, with the factorization of the last design (`_estimate_pole`), so a
retraction usually costs one factorization in all. The point it returns is always checked exactly. Quadratic convergence; it also stops when a step fails to halve
|δ| (round-off); at most 20 steps.

Within `tol` half-widths of the ridge the objective is within O(tol²) of its ridge value, and
that is all the ridge-follower needs: at `tol = 0.1` a retraction is usually one Newton step,
where 10⁻⁶ took about three. Measured over 8 seeds × 3 cases (2D, 300 LUs), 3 seeds (3D,
1000 LUs) and 4 seeds × 3 problems (1D): equal or better everywhere, 1.5–4× higher LDOS at
equal LUs in 2D and 3D. Far looser fails: with no retraction the follower drifts off the ridge.
"""
function retract(o::PoleObjective, p::AbstractVector; tol = 0.1)
    c = o.problem
    design, ω = c.design, c.ω
    q = collect(Float64, p)
    δprev = Inf
    near, last = o.near, o.last
    cheap = near !== nothing && (last === nothing || last[1] != q)
    for k in 1:20
        ε = material(c.physics, design, q)
        pole =
            cheap && near !== nothing ? _estimate_pole(near, c.condensed, ε, c.source[c.condensed.keep]; c.near_field) :
            nothing
        estimated = pole !== nothing
        estimated || (pole = _pole!(o, q, ε))
        δ, Γ = real(pole[1]) - ω, -imag(pole[1])
        cheap = estimated && k < 3 && abs(δ) > 2abs(Γ)      # a step this long misses: estimate again
        # After an estimate, take the step even within `tol`: points left where they are drift to the edge of the band, where the
        # objective jumps and the line search gets stuck (README.md, "What did not work").
        # converged, or at round-off: Newton converges quadratically, so a step that does not
        # halve |δ| means δ is no longer resolved in double precision
        !estimated && (abs(δ) <= tol * abs(Γ) || abs(δ) > abs(δprev) / 2) && break
        estimated || (δprev = δ)
        # minimum-norm Newton step on the free pixels; a pixel the step would push past a
        # bound is held there and the step recomputed without it (exact Newton on the rest)
        d = material_vjp(c.physics, design, q, pole[2])::Vector{Float64}
        # a pixel with d = 0, or d² below the smallest number, is not free: with only such pixels left the step would be 0/0
        free = (abs.(d) .> sqrt(floatmin())) .& (q .> 0 .|| δ .* d .> 0) .& (q .< 1 .|| δ .* d .< 0)
        any(free) || break
        free0 = copy(free)
        while any(free)
            step = q .- (δ / sum(abs2, d[free])) .* (d .* free)
            out = free .& ((step .< 0) .| (step .> 1))
            any(out) || (q .= step; break)
            free .&= .!out
        end
        # every pixel hit a bound: take the clamped step over the first free set instead of
        # leaving q unmoved (the halving test above still guards it)
        any(free) || (q .= clamp.(q .- (δ / sum(abs2, d[free0])) .* (d .* free0), 0, 1))
    end
    q
end
