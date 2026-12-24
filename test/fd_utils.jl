# Finite-difference helpers for gradient tests.

"""
    fd_directional(f, x, dx; h) -> central-difference estimate of d/dt f(x + t dx) at t = 0
"""
fd_directional(f, x, dx; h = 1e-6) = (f(x .+ h .* dx) - f(x .- h .* dx)) / 2h

"""
    check_gradient(f, g, x; directions=3, h=1e-6, rtol=1e-5, rng)

Compare the analytic directional derivative `Re(g ⋅ dx)` (real or complex `g`) against
central differences along random directions `dx` of the same element type as `x`.
"""
function check_gradient(f, g, x; directions = 3, h = 1e-6, rtol = 1e-5, atol = 0, rng = MersenneTwister(1))
    ok = true
    for _ in 1:directions
        dx = randn(rng, eltype(x), length(x))
        fd = fd_directional(f, x, dx; h)
        an = real(sum(g .* dx))
        good = isapprox(an, fd; rtol, atol)
        good || @warn "gradient mismatch" an fd relerr = abs(an - fd) / abs(fd)
        ok &= good
    end
    ok
end

# ∇δ in p, of the detuning δ = Re ω̂₀ − ω, at the last design a `PoleObjective` evaluated
function detuning_gradient(o)
    p, (_, gω̂, _) = o.last
    Uriel.Solve.material_vjp(o.problem.physics, o.problem.design, p, gω̂)
end
