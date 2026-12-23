"""
    Resonance

A resonant mode: complex frequency `ω` (Im ω < 0 for a leaky mode with e^{-iωt}),
eigenvector `u` (2-norm 1) of `K u = ω² M u`, and the Arnoldi convergence info.
"""
struct Resonance
    ω::ComplexF64
    u::Vector{ComplexF64}
    converged::Bool
end

"""
    quality_factor(ω₀) -> Float64
    quality_factor(mode) -> Float64

Quality factor `Re ω₀ / (−2 Im ω₀)` of a complex frequency, or of a mode from [`resonance`](@ref).
"""
quality_factor(ω₀::Number) = -real(ω₀) / 2imag(ω₀)
quality_factor(r::Resonance) = quality_factor(r.ω)

# Shift-invert Arnoldi for K u = λ M u (λ = ω²) around σ = ω_guess². The eigenvalue is polished with the complex-symmetric
# Rayleigh quotient uᵀKu / uᵀMu, which squares the eigenvector error: tol = 1e-8 gives ω₀ to ~1e-16.
"""
    resonance(physics, ε, ω_guess; x0, tol=1e-8) -> Resonance

The mode whose frequency is closest to `ω_guess`, for the permittivity `ε`. The result has the complex frequency `ω`
(negative imaginary part for a leaky mode), the field `u` with unit 2-norm, and `converged`.

- `x0`: start vector of the Arnoldi iteration.
- `tol`: tolerance on the Arnoldi residual.
"""
function resonance(
    prob::AbstractResonanceProblem,
    ε,
    ω_guess::Number;
    x0 = _default_start(system_size(prob)),
    tol::Real = 1e-8,
)
    F = _factor(system_matrix(prob, ε, ω_guess))
    θ, u, converged = _dominant(z -> F \ _mass_times(prob, ε, z), ComplexF64.(x0), tol)
    λ = _rayleigh(prob, ε, u)
    isfinite(λ) || (λ = ω_guess^2 + 1 / θ)
    Resonance(sqrt(λ), u, converged)
end

# The eigenvalue of largest magnitude of `op` and its unit eigenvector: Arnoldi from `v`,
# restarted from its best vector every `dim` steps
function _dominant(op, v, tol; dim::Int = 30, restarts::Int = 100)
    θ, u, converged = NaN + 0im, v ./ norm(v), false
    for _ in 1:restarts
        V, H = [u], zeros(ComplexF64, dim + 1, dim)
        for j in 1:dim
            w = op(V[j])
            for _ in 1:2, i in 1:j          # Gram–Schmidt, twice: orthogonal to round-off
                h = dot(V[i], w)
                H[i, j] += h
                w .-= h .* V[i]
            end
            H[j + 1, j] = norm(w)
            θs, Y = eigen(H[1:j, 1:j])
            k = argmax(abs.(θs))
            θ = θs[k]
            converged = abs(H[j + 1, j] * Y[j, k]) <= tol * abs(θ)
            if converged || j == dim
                u = sum(Y[i, k] .* V[i] for i in 1:j)
                u ./= norm(u)
                break
            end
            push!(V, w ./ H[j + 1, j])
        end
        converged && break
    end
    θ, u, converged
end

_default_start(n) = ComplexF64[1 + 0.1 * sin(17.0 * i) for i in 1:n]  # deterministic, generic

function _rayleigh(prob, ε, u)
    K = stiffness(prob, ε)
    transpose(u) * (K * u) / _bilinear_mass(prob, ε, u, u)
end
