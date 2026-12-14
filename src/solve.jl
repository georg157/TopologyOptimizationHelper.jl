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
factorization of `A(ε, ω)`, or `solver` a [`ShiftedSolver`](@ref) (any nearby shift).
One linear solve for real `b`, two for complex `b`.
"""
function ldos_gradient(prob::AbstractResonanceProblem, ε, ω, b; F = nothing, solver = nothing)
    solver === nothing && F === nothing && (F = lu(system_matrix(prob, ε, ω)))
    linsolve_(r) = solver === nothing ? F \ r : solve(solver, ω, r)
    v = linsolve_(b)
    # z = b†v is holomorphic in ε; adjoint λ = A⁻ᵀ conj(b) = A⁻¹ conj(b)  (A symmetric)
    λ = isreal(b) ? v : linsolve_(conj(b))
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
              tol=1e-8, accept_overlap=0.9) -> Resonance

Resonance of `K u = λ M u` by shift-invert Arnoldi around `σ = ω_guess²`.

* Without `u_prev`: the eigenvalue closest to σ (`x0` is only a starting vector).
* With `u_prev` (mode tracking): among the `howmany` eigenpairs nearest σ, the one with the
  largest overlap |u_prev† u|/‖u‖ (u_prev normalized), so an optimizer cannot silently hop
  to a different mode when two resonances cross. Fast path: the single nearest mode is
  computed first and accepted if its overlap is ≥ `accept_overlap` (> 1/√2 means no other
  mode can overlap more), which gives the same answer at a third of the cost.

`F` may be a factorization of `K − σM` to reuse. The eigenvalue is polished with the
complex-symmetric Rayleigh quotient `uᵀKu / uᵀMu`, which squares the eigenvector error:
`tol = 1e-8` on the Arnoldi residual gives ω₀ to ~1e-16 and its gradient to ~1e-9.
"""
function resonance(
    prob::AbstractResonanceProblem,
    ε,
    ω_guess::Real;
    u_prev = nothing,
    x0 = nothing,
    howmany::Integer = 4,
    F = nothing,
    tol::Real = 1e-8,
    accept_overlap::Real = 0.9,
)
    σ = ω_guess^2
    F === nothing && (F = lu(system_matrix(prob, ε, ω_guess)))
    n = parameter_length(prob)
    op = if mass_matrix_is_diagonal(prob)
        m = mass_diagonal(prob, ε)
        z -> F \ (m .* z)
    else
        M = mass(prob, ε)
        z -> F \ (M * z)
    end
    arnoldi(start, nev) = eigsolve(
        op,
        start,
        nev,
        :LM,
        Arnoldi(; tol, krylovdim = nev == 1 ? 12 : 3nev + 4, maxiter = 500, verbosity = 0),
    )

    if u_prev === nothing
        θs, us, info = arnoldi(ComplexF64.(something(x0, _default_start(n))), 1)
        return _polished(prob, ε, σ, θs[1], us[1], info.converged >= 1)
    end
    uref = u_prev ./ norm(u_prev)
    # fast path: nearest mode, started from the reference
    θs, us, info = arnoldi(ComplexF64.(uref), 1)
    if info.converged >= 1 && abs(dot(uref, us[1])) / norm(us[1]) >= accept_overlap
        return _polished(prob, ε, σ, θs[1], us[1], true)
    end
    # full rule. An exact eigenvector spans a 1-dimensional invariant subspace, which would
    # hide every other candidate: mix in a small generic component.
    θs, us, info = arnoldi(uref .+ 1e-3 .* _default_start(n) ./ sqrt(n), howmany)
    k = argmax([abs(dot(uref, u)) / norm(u) for u in us])
    _polished(prob, ε, σ, θs[k], us[k], info.converged >= min(k, howmany))
end

function _polished(prob, ε, σ, θ, u, converged)
    u = u / norm(u)
    λ = _rayleigh(prob, ε, u)
    isfinite(λ) || (λ = σ + 1 / θ)
    Resonance(sqrt(λ), u, converged)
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

# --------------------------------------------------------------------------------------
# One factorization per design: shifted solves

"""
    ShiftedSolver(prob, ε, σ; F=nothing)

Holds a sparse LU factorization of `A(σ) = K − σ²M(ε)` and solves `A(ω) x = r` for any
nearby `ω` with it:

* `ω == σ` — direct triangular solves;
* `ω ≠ σ` — GMRES on the left-preconditioned system `A(σ)⁻¹A(ω) x = A(σ)⁻¹r` plus
  iterative refinement, until the normwise backward error `‖A(ω)x − r‖ / (‖A(ω)‖‖x‖ + ‖r‖)`
  is at most `backward_tol` (the accuracy class of a direct LU). If that fails within
  `max_refinements`, it falls back to a fresh factorization of `A(ω)`, reusing the
  symbolic analysis.

Passing the factorization of a previous design as `F` reuses its symbolic analysis
(`lu!`), as the sparsity pattern of `A` never changes.
"""
mutable struct ShiftedSolver{P <: AbstractResonanceProblem, FT}
    prob::P
    ε::Vector{ComplexF64}
    σ::Float64
    F::FT
    backward_tol::Float64
    max_refinements::Int
    stats::Dict{Symbol, Int}
end

function ShiftedSolver(
    prob::AbstractResonanceProblem,
    ε,
    σ::Real;
    F = nothing,
    backward_tol::Real = 1e-13,
    max_refinements::Integer = 4,
)
    A = system_matrix(prob, ε, σ)
    F = F === nothing ? lu(A) : lu!(F, A)
    ShiftedSolver(
        prob,
        ComplexF64.(ε),
        Float64(σ),
        F,
        Float64(backward_tol),
        Int(max_refinements),
        Dict(:direct => 0, :gmres => 0, :refactor => 0),
    )
end

_normest1(A::SparseMatrixCSC) = maximum(sum(abs, view(A.nzval, nzrange(A, j))) for j in 1:size(A, 2))

function _backward_error(A, x, r, nA)
    res = norm(A * x - r, 1)
    res / (nA * norm(x, 1) + norm(r, 1))
end

"""
    solve(S::ShiftedSolver, ω, r) -> x  with  A(ω) x = r
"""
function solve(S::ShiftedSolver, ω::Real, r::AbstractVector)
    if ω == S.σ
        S.stats[:direct] += 1
        return S.F \ r
    end
    A = system_matrix(S.prob, S.ε, ω)
    nA = _normest1(A)
    x = S.F \ r
    for _ in 1:(S.max_refinements)
        _backward_error(A, x, r, nA) <= S.backward_tol && (S.stats[:gmres] += 1; return x)
        res = r - A * x
        rhs = S.F \ res
        # KrylovKit's `tol` is absolute: make it relative to this correction's rhs
        gm = GMRES(; krylovdim = 30, maxiter = 2, tol = 1e-14 * norm(rhs), verbosity = 0)
        d, _ = linsolve(z -> S.F \ (A * z), rhs, zero(res), gm)
        x .+= d
    end
    _backward_error(A, x, r, nA) <= S.backward_tol && (S.stats[:gmres] += 1; return x)
    S.stats[:refactor] += 1
    lu(A) \ r
end
