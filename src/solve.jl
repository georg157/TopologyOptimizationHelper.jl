# Driven solves, resonances, and their adjoint gradients.
#
# Gradient convention: for a real quantity f(ε) of the complex parameter vector ε we
# return the complex vector g with   δf = Re(Σᵢ gᵢ δεᵢ)   for any complex perturbation δε.
# For holomorphic quantities (ω₀, bᵀA⁻¹b) we return the ordinary complex derivative h,
# from which g = h (real part) or g = -i h (imaginary part).

# --------------------------------------------------------------------------------------
# Driven response and LDOS

"""
    ldos(prob, ε, ω, b) -> Float64

Local density of states `Im(b† A(ω)⁻¹ b)` for the source `b`, where `A = K − ω²M(ε)`.
With the paper-v1 normalization (unit point source, no cell-volume factor) this equals
paper-v1's `-imag(v' * b)`. Divide by [`vacuum_ldos`](@ref) for an enhancement factor.
"""
ldos(prob::AbstractResonanceProblem, ε, ω, b) = imag(dot(b, lu(system_matrix(prob, ε, ω)) \ b))

"""
    vacuum_ldos(prob, ω, b; ε_vacuum=1)

LDOS of the same source in a homogeneous medium (used for normalization).
"""
vacuum_ldos(prob::AbstractResonanceProblem, ω, b; ε_vacuum = 1) =
    ldos(prob, fill(ComplexF64(ε_vacuum), parameter_length(prob)), ω, b)

"""
    ldos_gradient(prob, ε, ω, b; F=lu(A)) -> (L, gε, ∂L∂ω, v)

LDOS together with its gradient `gε` (δL = Re(gε ⋅ δε)) and its partial derivative with
respect to the frequency `ω` at fixed ε (PML held at `ω_pml`). `F` may be a precomputed
factorization of `A(ε, ω)`. One linear solve for real `b`, two for complex `b`.
"""
function ldos_gradient(prob::AbstractResonanceProblem, ε, ω, b; F = nothing, v = nothing)
    if v === nothing
        F === nothing && (F = lu(system_matrix(prob, ε, ω)))
        v = F \ b
    end
    # z = b†v is holomorphic in ε; adjoint λ = A⁻ᵀ conj(b) = A⁻¹ conj(b)  (A symmetric)
    λ = isreal(b) ? v : (F === nothing ? lu(system_matrix(prob, ε, ω)) : F) \ conj(b)
    z = dot(b, v)
    dz_dε = ω^2 .* mass_vjp(prob, ε, λ, v) .- stiffness_vjp(prob, ε, λ, v)
    dz_dω = 2ω * _bilinear_mass(prob, ε, λ, v)
    imag(z), -im .* dz_dε, imag(dz_dω), v
end

# aᵀ M(ε) c
_bilinear_mass(prob, ε, a, c) =
    mass_matrix_is_diagonal(prob) ? sum(a .* mass_diagonal(prob, ε) .* c) : transpose(a) * (mass(prob, ε) * c)

# --------------------------------------------------------------------------------------
# Resonances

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
    quality_factor(ω₀) = Re ω₀ / (−2 Im ω₀)
"""
quality_factor(ω₀::Number) = -real(ω₀) / 2imag(ω₀)
quality_factor(r::Resonance) = quality_factor(r.ω)

"""
    resonance(prob, ε, ω_guess; u_prev=nothing, x0=nothing, howmany=4, F=nothing,
              tol=1e-10) -> Resonance

Resonance of `K u = λ M u` by shift-invert Arnoldi around `σ = ω_guess²`.

* Without `u_prev`, returns the eigenvalue closest to σ.
* With `u_prev` (mode tracking), returns among the `howmany` eigenpairs nearest σ the one
  with the largest overlap |u_prev† u|, so an optimizer cannot silently hop to a
  different mode when two resonances cross.

`F` may be a factorization of `K − σM` to reuse. The eigenvalue is polished with the
(complex-symmetric) Rayleigh quotient `uᵀKu / uᵀMu`, which is second-order accurate.
"""
function resonance(
    prob::AbstractResonanceProblem,
    ε,
    ω_guess::Real;
    u_prev = nothing,
    x0 = nothing,
    howmany::Integer = 4,
    F = nothing,
    tol::Real = 1e-10,
    krylovdim::Integer = 30,
)
    σ = ω_guess^2
    F === nothing && (F = lu(system_matrix(prob, ε, ω_guess)))
    n = parameter_length(prob)
    nev = u_prev === nothing ? 1 : howmany
    # An exact previous eigenvector spans a 1-dimensional invariant subspace, which would
    # hide every other candidate mode from the tracker: mix in a small generic component.
    start = if u_prev === nothing
        ComplexF64.(something(x0, _default_start(n)))
    else
        u_prev ./ norm(u_prev) .+ 1e-3 .* _default_start(n) ./ sqrt(n)
    end
    op = if mass_matrix_is_diagonal(prob)
        m = mass_diagonal(prob, ε)
        z -> F \ (m .* z)
    else
        M = mass(prob, ε)
        z -> F \ (M * z)
    end
    θs, us, info = eigsolve(
        op,
        start,
        nev,
        :LM,
        Arnoldi(; tol, krylovdim = max(krylovdim, 2nev + 2), maxiter = 300, verbosity = 0),
    )
    k = 1
    if u_prev !== nothing
        overlaps = [abs(dot(u_prev, u)) / norm(u) for u in us]
        k = argmax(overlaps)
    end
    u = us[k] / norm(us[k])
    λ = _rayleigh(prob, ε, u)
    isfinite(λ) || (λ = σ + 1 / θs[k])
    Resonance(sqrt(λ), u, info.converged >= min(k, nev))
end

_default_start(n) = ComplexF64[1 + 0.1 * sin(17.0 * i) for i in 1:n]  # deterministic, generic

function _rayleigh(prob, ε, u)
    K = stiffness(prob, ε)
    transpose(u) * (K * u) / _bilinear_mass(prob, ε, u, u)
end

"""
    resonance_gradient(prob, ε, r::Resonance) -> dω₀/dε  (complex, holomorphic)

Eigenvalue sensitivity for complex-symmetric pencils:
`dλ = uᵀ(dK − λ dM)u / (uᵀMu)`, `dω₀ = dλ / 2ω₀`. Since ω₀ is holomorphic in ε, the
returned `g` is itself the `δf = Re(g⋅δε)` gradient of `Re ω₀`, and `-im .* g` is that of
`Im ω₀`.
"""
function resonance_gradient(prob::AbstractResonanceProblem, ε, r::Resonance)
    u, ω₀ = r.u, r.ω
    λ = ω₀^2
    uMu = _bilinear_mass(prob, ε, u, u)
    (stiffness_vjp(prob, ε, u, u) .- λ .* mass_vjp(prob, ε, u, u)) ./ (2ω₀ * uMu)
end
