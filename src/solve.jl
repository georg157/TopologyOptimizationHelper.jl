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
    ldos_gradient(prob, ε, ω, b; F, solver) -> (L, gε, ∂L∂ω, v)

LDOS together with its gradient `gε` (δL = Re(gε ⋅ δε)) and its partial derivative with
respect to the frequency `ω` at fixed ε (PML held at `ω_pml`). `F` may be a precomputed
factorization of `A(ε, ω)`, or `solver` a [`ShiftedSolver`](@ref) (any nearby shift).
One linear solve for real `b`, two for complex `b`.
"""
function ldos_gradient(prob::AbstractResonanceProblem, ε, ω, b; F = nothing, solver = nothing, x0 = nothing)
    solver === nothing && F === nothing && (F = _factor(system_matrix(prob, ε, ω)))
    linsolve_(r; x0 = nothing) = solver === nothing ? F \ r : solve(solver, ω, r; x0)
    v = linsolve_(b; x0)
    # z = b†v is holomorphic in ε; adjoint λ = A⁻ᵀ conj(b) = A⁻¹ conj(b)  (A symmetric)
    λ = isreal(b) ? v : linsolve_(conj(b))
    z = dot(b, v)
    dz_dε = _bilinear_vjp(prob, ε, ((-1, ω^2, λ, v),))
    dz_dω = 2ω * _bilinear_mass(prob, ε, λ, v, ω)
    imag(z), -im .* dz_dε, imag(dz_dω), v
end

"""
    source_pole(prob, ε, ω, b; F, solver) -> (ω̂₀, gω̂₀, x, (y, w))

The resonance that the source `b` excites near `ω`, without an eigensolve. Two steps of
inverse iteration from `b`, `x = A⁻¹b` and `y = A⁻¹Mx`, give the Rayleigh quotient

    λ̂₀ = ω² + xᵀMx / xᵀMy,    ω̂₀ = √λ̂₀.

With `G(λ) = bᵀA(λ)⁻¹b` (λ = ω²), `xᵀMx = G′` and `2xᵀMy = G″`, so `λ̂₀ − λ = 2G′/G″`: the
pole of `G ≈ a + c/(λ₀ − λ)`, exact for one resonance on any smooth background. Each mode
enters weighted by its coupling to `b` and by its distance from ω, so ω̂₀ is the mode the
source sees; when no single mode dominates (a gray start) it is an effective, broad pole.

`gω̂₀` is the holomorphic derivative, δω̂₀ = Σ gω̂₀ δε; it costs one more solve, `w = A⁻¹My`.
`x`, `y`, `w` are returned for reuse (they span the start of the Krylov space of `A(ω′)`
for any `ω′`, see [`ldos_gradient`](@ref)'s `x0`). Three solves in all, on one factorization at ω (`solver`, a
[`ShiftedSolver`](@ref) at σ = ω, or `F`).
"""
function source_pole(prob::AbstractResonanceProblem, ε, ω, b; F = nothing, solver = nothing)
    solver === nothing && F === nothing && (F = _factor(system_matrix(prob, ε, ω)))
    linsolve_(r) = solver === nothing ? F \ r : solve(solver, ω, r)
    x = linsolve_(b)
    y = linsolve_(_mass_times(prob, ε, x))
    h = _curvature_times(prob, x)      # 0 when A is linear in ω²
    w = linsolve_(_mass_times(prob, ε, y) .+ h)
    N = _bilinear_mass(prob, ε, x, x)
    D = _bilinear_mass(prob, ε, x, y) + sum(x .* h)
    ω̂ = sqrt(ω^2 + N / D)
    # aᵀ δA c = δ(aᵀKc) − ω² δ(aᵀMc) and δx = −A⁻¹ δA x:
    #   δN = xᵀδM x − 2 yᵀδA x,   δD = 2 xᵀδM y − 2 wᵀδA x − yᵀδA y
    # and δω̂ = (δN/D − N δD/D²)/2ω̂: one VJP of all five bilinear terms, (α_K, β_M, a, c)
    cN, cD = 1 / (2ω̂ * D), -N / (2ω̂ * D^2)
    terms = ((0, cN, x, x), (-2cN, 2ω^2 * cN, y, x), (0, 2cD, x, y), (-2cD, 2ω^2 * cD, w, x), (-cD, ω^2 * cD, y, y))
    ω̂, _bilinear_vjp(prob, ε, terms), x, (y, w)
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
    ω_guess::Number;
    u_prev = nothing,
    x0 = nothing,
    howmany::Integer = 4,
    F = nothing,
    tol::Real = 1e-8,
    accept_overlap::Real = 0.9,
)
    σ = ω_guess^2
    F === nothing && (F = _factor(system_matrix(prob, ε, ω_guess)))
    n = system_size(prob)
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

_curvature_times(prob, x) = false

# M(ε) u
_mass_times(prob, ε, u) = mass_matrix_is_diagonal(prob) ? mass_diagonal(prob, ε) .* u : mass(prob, ε) * u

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
# Sparse factorization used by ShiftedSolver: (A, previous factorization or nothing) -> F
# with F \\ r. The previous one is reused for its symbolic analysis (A's pattern is fixed).
_umfpack(A, F) = F isa SparseArrays.UMFPACK.UmfpackLU ? lu!(F, A) : lu(A)
const _FACTORIZE = Ref{Any}(_umfpack)
# a fresh factorization with the selected backend (see set_linear_solver!)
_factor(A) = _FACTORIZE[](A, nothing)

"""
    set_linear_solver!(backend = :umfpack; threads = Sys.CPU_THREADS) -> backend

Choose the sparse direct solver behind every factorization (all [`ShiftedSolver`](@ref)s):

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

mutable struct ShiftedSolver{P <: AbstractResonanceProblem, FT}
    prob::P
    ε::Vector{ComplexF64}
    σ::ComplexF64
    F::FT
    backward_tol::Float64
    max_refinements::Int
    stats::Dict{Symbol, Int}
    mode::Any       # nothing, or (λ₀, u, uᵀMu) of a resonance near σ: deflated preconditioner
end

function ShiftedSolver(
    prob::AbstractResonanceProblem,
    ε,
    σ::Number;
    F = nothing,
    backward_tol::Real = 1e-13,
    max_refinements::Integer = 4,
)
    A = system_matrix(prob, ε, σ)
    F = _FACTORIZE[](A, F)
    ShiftedSolver(
        prob,
        ComplexF64.(ε),
        ComplexF64(σ),
        F,
        Float64(backward_tol),
        Int(max_refinements),
        Dict(:direct => 0, :gmres => 0, :refactor => 0),
        nothing,
    )
end

# Whether solves with a factorization may miss the backward-error target (a backend that
# perturbs small pivots says so; the solve at σ is then checked and refined)
_inexact(F) = false

_normest1(A::SparseMatrixCSC) = maximum(sum(abs, view(A.nzval, nzrange(A, j))) for j in 1:size(A, 2))

_backward_error(A, x, r, nA) = last(_residual(A, x, r, nA))
# r − Ax and its normwise backward error
function _residual(A, x, r, nA)
    res = mul!(copy(r), A, x, -1, 1)
    res, norm(res, 1) / (nA * norm(x, 1) + norm(r, 1))
end

# A(σ)⁻¹, plus, with a known resonance (λ₀ = ω₀², u) near σ, the change of its pole term
# u uᵀ/((λ₀ − z²) uᵀMu) from σ to ω: the near-singular direction of A(ω) at high Q is then
# exact and the refinement converges in a few solves (one solve per application, as before).
function _preconditioner(S::ShiftedSolver, ω)
    S.mode === nothing && return r -> S.F \ r
    λ₀, u, uMu = S.mode
    γ = (1 / (λ₀ - ω^2) - 1 / (λ₀ - S.σ^2)) / uMu
    r -> (z = S.F \ r; z .+= (γ * (transpose(u) * r)) .* u; z)
end

"""
    solve(S::ShiftedSolver, ω, r; x0=nothing) -> x  with  A(ω) x = r

`x0`: an optional guess. It is returned as is if it already meets the backward-error
target; otherwise the refinement starts from it (or from `A(σ)⁻¹r` without one).
"""
function solve(S::ShiftedSolver, ω::Number, r::AbstractVector; x0 = nothing)
    if ω == S.σ
        S.stats[:direct] += 1
        _inexact(S.F) || return S.F \ r
        x0 = S.F \ r       # perturbed pivots: check it and refine like a shifted solve
    end
    A = system_matrix(S.prob, S.ε, ω)
    nA = _normest1(A)
    pc = _preconditioner(S, ω)
    # a given guess is never worse than A(σ)⁻¹r: that direction is already in its span
    x = x0 === nothing ? pc(r) : collect(x0)
    res, e = _residual(A, x, r, nA)
    for _ in 1:(S.max_refinements)
        e <= S.backward_tol && (S.stats[:gmres] += 1; return x)
        rhs = pc(res)
        # one preconditioned (Richardson) step is often enough near the ridge
        xr = x .+ rhs
        resr, er = _residual(A, xr, r, nA)
        if er <= e / 100
            x, res, e = xr, resr, er
            continue
        end
        # each correction only needs a few digits: the outer loop re-checks the backward error.
        # KrylovKit's `tol` is absolute: make it relative to this correction's rhs
        gm = GMRES(; krylovdim = 30, maxiter = 2, tol = 1e-4 * norm(rhs), verbosity = 0)
        d, _ = linsolve(z -> pc(A * z), rhs, rhs, gm)
        x .+= d
        res, e = _residual(A, x, r, nA)
    end
    e <= S.backward_tol && (S.stats[:gmres] += 1; return x)
    S.stats[:refactor] += 1
    _FACTORIZE[](A, nothing) \ r
end
