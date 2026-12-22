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
ldos(prob::AbstractResonanceProblem, ε, ω, b) = imag(dot(b, _factor(system_matrix(prob, ε, ω)) \ b))

"""
    vacuum_ldos(prob, ω, b; ε_vacuum=1)

LDOS of the same source in a homogeneous medium (used for normalization).
"""
vacuum_ldos(prob::AbstractResonanceProblem, ω, b; ε_vacuum = 1) =
    ldos(prob, fill(ComplexF64(ε_vacuum), parameter_length(prob)), ω, b)

"""
    complex_frequency(ω, q_bandwidth) -> ω̃ = ω (1 + i / 2q_bandwidth)

Complex frequency at which [`averaged_ldos`](@ref) evaluates the LDOS: `ω + iΓ` with the
Lorentzian half-width `Γ = ω / 2q_bandwidth` (full width ω/q_bandwidth).
"""
complex_frequency(ω, q_bandwidth) = ω * (1 + im / (2q_bandwidth))

"""
    averaged_ldos(prob, ε, ω, b; q_bandwidth) -> Float64

**Bandwidth-averaged LDOS** (Liang & Johnson, Opt. Express 21, 30812 (2013)): the LDOS
averaged over a Lorentzian window of full width `ω/q_bandwidth` centred at `ω`,

    ⟨LDOS⟩(ω) = ∫ LDOS(ω′) (Γ/π) / ((ω′ − ω)² + Γ²) dω′  =  Im[b† A(ω + iΓ)⁻¹ b],
    Γ = ω / 2q_bandwidth.

The second form follows by contour integration, because the Green's function `A(ω)⁻¹` is
analytic in the upper half plane (e^{-iωt}, passive media, all resonances have Im ω₀ < 0).
It is computed exactly as the second form, i.e. one ordinary solve at a complex frequency.
(Our PML is stretched at the fixed `ω_pml`, so the mirror poles −ω̄₀ also enter the
contour, and the equality to the real-axis average holds only up to O(1/q_bandwidth).)

What it does to a resonance ω₀ = ω_r − iω_r/2Q near ω: the response saturates at an
effective quality factor `1/Q_eff = 1/Q + 1/q_bandwidth`. So:

- it rewards Q only up to ≈ `q_bandwidth` (the physically meaningful Q for a source or
  detector of that bandwidth), which removes the precision floor at Q ≳ 10¹⁴;
- `A(ω + iΓ)` is never closer than Γ to singular, so the solve is well conditioned;
- every resonance within ≈ Γ of ω contributes, so no eigensolve, mode tracking, or
  frequency constraint is needed: maximizing ⟨LDOS⟩ at ω pulls a mode onto ω by itself;
- the landscape is smoothed on the scale Γ. Small `q_bandwidth` gives a broad, smooth
  landscape. [`PoleObjective`](@ref) sets Γ to the pole's own distance from ω.
"""
averaged_ldos(prob::AbstractResonanceProblem, ε, ω, b; q_bandwidth::Real) =
    ldos(prob, ε, complex_frequency(ω, q_bandwidth), b)

"""
    ldos_gradient(prob, ε, ω, b; F, v = F \\ b) -> (L, gε, ∂L∂ω, ∂L∂W)

LDOS together with its gradient `gε` (δL = Re(gε ⋅ δε)) and its derivatives with respect to
the real and the imaginary part of the frequency `ω` at fixed ε (PML held at `ω_pml`). `F`
may be a precomputed factorization of `A(ε, ω)`, and `v` the field `A⁻¹b` if it is already
known. One linear solve for real `b`, two for complex `b`.
"""
function ldos_gradient(prob::AbstractResonanceProblem, ε, ω, b; F = _factor(system_matrix(prob, ε, ω)), v = F \ b)
    # z = b†v is holomorphic in ε; adjoint λ = A⁻ᵀ conj(b) = A⁻¹ conj(b)  (A symmetric)
    λ = isreal(b) ? v : F \ conj(b)
    z = dot(b, v)
    dz_dε = _bilinear_vjp(prob, ε, ((-1, ω^2, λ, v),))
    dz_dω = 2ω * _bilinear_mass(prob, ε, λ, v, ω)
    imag(z), -im .* dz_dε, imag(dz_dω), real(dz_dω)
end

"""
    source_pole(prob, ε, ω, b; F) -> (ω̂₀, gω̂₀, [x y w])

The resonance that the source `b` excites near `ω`, without an eigensolve. Two steps of
inverse iteration from `b`, `x = A⁻¹b` and `y = A⁻¹Mx`, give the Rayleigh quotient

    λ̂₀ = ω² + xᵀMx / xᵀMy,    ω̂₀ = √λ̂₀.

With `G(λ) = bᵀA(λ)⁻¹b` (λ = ω²), `xᵀMx = G′` and `2xᵀMy = G″`, so `λ̂₀ − λ = 2G′/G″`: the
pole of `G ≈ a + c/(λ₀ − λ)`, exact for one resonance on any smooth background. Each mode
enters weighted by its coupling to `b` and by its distance from ω, so ω̂₀ is the mode the
source sees; when no single mode dominates (a gray start) it is an effective, broad pole.

`gω̂₀` is the holomorphic derivative, δω̂₀ = Σ gω̂₀ δε; it costs one more solve, `w = A⁻¹My`.
Three solves in all, on one factorization `F` of `A(ε, ω)`; the three fields are returned too.
"""
function source_pole(prob::AbstractResonanceProblem, ε, ω, b; F = _factor(system_matrix(prob, ε, ω)))
    x = F \ b
    Mx = _mass_times(prob, ε, x)
    y = F \ Mx
    h = _curvature_times(prob, x)      # 0 when A is linear in ω²
    w = F \ (_mass_times(prob, ε, y) .+ h)
    N = sum(x .* Mx)
    D = sum(y .* Mx) + sum(x .* h)
    ω̂ = sqrt(ω^2 + N / D)
    # aᵀ δA c = δ(aᵀKc) − ω² δ(aᵀMc) and δx = −A⁻¹ δA x:
    #   δN = xᵀδM x − 2 yᵀδA x,   δD = 2 xᵀδM y − 2 wᵀδA x − yᵀδA y
    # and δω̂ = (δN/D − N δD/D²)/2ω̂: one VJP of all five bilinear terms, (α_K, β_M, a, c)
    cN, cD = 1 / (2ω̂ * D), -N / (2ω̂ * D^2)
    terms = ((0, cN, x, x), (-2cN, 2ω^2 * cN, y, x), (0, 2cD, x, y), (-2cD, 2ω^2 * cD, w, x), (-cD, ω^2 * cD, y, y))
    ω̂, _bilinear_vjp(prob, ε, terms), hcat(x, y, w)
end

# v = A⁻¹b from the span of the columns of `V` and a factorization `F` of a nearby matrix, or
# `nothing` if factorizing A is cheaper. The choice is about cost only: v is accepted when both
# ways give the same objective in double precision.
#
# Galerkin projection gives v with residual r = b − Av ⟂ span (without conjugation), so, as A = Aᵀ,
#     bᵀA⁻¹b − bᵀv = rᵀA⁻¹r :   the LDOS error is second order in the field error e = A⁻¹r.
# d = F⁻¹r measures e. (On the resonance, which dominates, it overestimates it: ω + iW is farther
# from the pole than ω is.) With ‖d‖ ≤ √eps ‖v‖ the gradient is exact to √eps and the LDOS to
# round-off. Otherwise d joins the span. The errors fall geometrically; when at the measured rate
# `most` directions would not do, the work is better spent on factorizing A.
function _solve_in_span(A, b, V, F; tol = sqrt(eps()), most = 8)
    Q = Matrix(qr(V ./ sqrt.(sum(abs2, V; dims = 1))).Q)
    AQ = transpose(A) * Q              # = A Q, and faster for a sparse A
    last = Inf
    while true
        v = Q * ((transpose(Q) * AQ) \ (transpose(Q) * b))
        d = F \ (b - transpose(A) * v)
        e = norm(d) / norm(v)
        e <= tol && return v
        k = most - size(Q, 2)
        # NaN (nothing resolvable) must give up too
        (k > 0 && e < last && (last == Inf || e * (e / last)^k <= tol)) || return nothing
        last = e
        q = normalize(d)
        for _ in 1:2                   # Gram–Schmidt, twice: orthogonal to round-off
            q = normalize(q - Q * (Q' * q))
        end
        Q, AQ = hcat(Q, q), hcat(AQ, transpose(A) * q)
    end
end

# aᵀ M(ε) c. A problem that is not linear in ω² (`Condensed`) uses −∂A/∂(ω²) at ω for M, and
# `_curvature_times` returns −½ ∂²A/∂(ω²)² x.
_bilinear_mass(prob, ε, a, c, ω = nothing) =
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
    resonance(prob, ε, ω_guess; x0, tol=1e-8) -> Resonance

The resonance of `K u = λ M u` closest to `ω_guess` (λ = ω²), by shift-invert Arnoldi around
`σ = ω_guess²` from the start vector `x0`. The eigenvalue is polished with the
complex-symmetric Rayleigh quotient `uᵀKu / uᵀMu`, which squares the eigenvector error:
`tol = 1e-8` on the Arnoldi residual gives ω₀ to ~1e-16.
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
function _dominant(op, v, tol; dim = 30, restarts = 100)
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

_curvature_times(prob, x) = false

# M(ε) u
_mass_times(prob, ε, u) = mass_matrix_is_diagonal(prob) ? mass_diagonal(prob, ε) .* u : mass(prob, ε) * u

# --------------------------------------------------------------------------------------
# Sparse direct solvers

# The sparse factorization behind every solve: (A, previous factorization or nothing) -> F
# with F \\ r. The previous one is reused for its symbolic analysis (A's pattern is fixed).
# `dense_block` tells that A holds one (the rim of a condensed problem), for the ordering.
_umfpack(A, F; dense_block = false) = F isa SparseArrays.UMFPACK.UmfpackLU ? lu!(F, A) : lu(A)
const _FACTORIZE = Ref{Any}(_umfpack)
# a fresh factorization with the selected backend (see set_linear_solver!)
_factor(A) = _FACTORIZE[](A, nothing)

"""
    set_linear_solver!(backend = :umfpack; threads = Sys.CPU_THREADS) -> backend

Choose the sparse direct solver behind every factorization:

* `:umfpack` (default): SparseArrays' UMFPACK LU, single-threaded.
* `:pardiso`: MKL Pardiso, a complex-symmetric LDLᵀ of the lower triangle (A = Aᵀ, see the
  physics invariants) on `threads` threads. Needs `import Pardiso` (a package extension;
  MKL, x86-64). It also sets BLAS to one thread: MKL's and OpenBLAS's threads otherwise
  compete for the same cores (measured 3× slower). On a 2D problem at 22 500 unknowns it
  factorizes 6× faster than UMFPACK on 4 threads; whole optimizations ran 3× faster.

Loading Pardiso (`import Pardiso`) on a machine with more than one core selects
`:pardiso` with all cores; call `set_linear_solver!(:umfpack)` to go back. The setting is
global and stays until changed.
"""
function set_linear_solver!(backend::Symbol = :umfpack; threads::Integer = Sys.CPU_THREADS)
    _FACTORIZE[] = backend == :umfpack ? _umfpack : _factorizer(Val(backend), Int(threads))
    backend
end
_factorizer(::Val{B}, threads) where {B} = throw(
    ArgumentError(
        B == :pardiso ? "the :pardiso linear solver needs `import Pardiso` (MKL, x86-64)" :
        "unknown linear solver :$B (use :umfpack or :pardiso)",
    ),
)
