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
  landscape, which is what makes bandwidth continuation effective (see
  [`bandwidth_continuation`](@ref)).
"""
averaged_ldos(prob::AbstractResonanceProblem, ε, ω, b; q_bandwidth::Real) =
    ldos(prob, ε, complex_frequency(ω, q_bandwidth), b)

"""
    ldos_gradient(prob, ε, ω, b; F=lu(A)) -> (L, gε, ∂L∂ω, v)

LDOS together with its gradient `gε` (δL = Re(gε ⋅ δε)) and its partial derivative with
respect to the frequency `ω` at fixed ε (PML held at `ω_pml`). `F` may be a precomputed
factorization of `A(ε, ω)`, or `solver` a [`ShiftedSolver`](@ref) (any nearby shift).
One linear solve for real `b`, two for complex `b`.
"""
function ldos_gradient(prob::AbstractResonanceProblem, ε, ω, b; F = nothing, solver = nothing, x0 = nothing)
    solver === nothing && F === nothing && (F = lu(system_matrix(prob, ε, ω)))
    linsolve_(r; x0 = nothing) = solver === nothing ? F \ r : solve(solver, ω, r; x0)
    v = linsolve_(b; x0)
    # z = b†v is holomorphic in ε; adjoint λ = A⁻ᵀ conj(b) = A⁻¹ conj(b)  (A symmetric)
    λ = isreal(b) ? v : linsolve_(conj(b))
    z = dot(b, v)
    dz_dε = ω^2 .* mass_vjp(prob, ε, λ, v) .- stiffness_vjp(prob, ε, λ, v)
    dz_dω = 2ω * _bilinear_mass(prob, ε, λ, v)
    imag(z), -im .* dz_dε, imag(dz_dω), v
end

"""
    source_pole(prob, ε, ω, b; F=lu(A(ω)), solver=nothing) -> (ω̂₀, gω̂₀, x, (y, w))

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
    solver === nothing && F === nothing && (F = lu(system_matrix(prob, ε, ω)))
    linsolve_(r) = solver === nothing ? F \ r : solve(solver, ω, r)
    x = linsolve_(b)
    y = linsolve_(_mass_times(prob, ε, x))
    w = linsolve_(_mass_times(prob, ε, y))
    N = _bilinear_mass(prob, ε, x, x)
    D = _bilinear_mass(prob, ε, x, y)
    ω̂ = sqrt(ω^2 + N / D)
    # aᵀ δA c = δ(aᵀKc) − ω² δ(aᵀMc) and δx = −A⁻¹ δA x:
    #   δN = xᵀδM x − 2 yᵀδA x,   δD = 2 xᵀδM y − 2 wᵀδA x − yᵀδA y
    dA(a, c) = stiffness_vjp(prob, ε, a, c) .- ω^2 .* mass_vjp(prob, ε, a, c)
    dN = mass_vjp(prob, ε, x, x) .- 2 .* dA(y, x)
    dD = 2 .* mass_vjp(prob, ε, x, y) .- 2 .* dA(w, x) .- dA(y, y)
    ω̂, ((dN .* D .- N .* dD) ./ D^2) ./ (2ω̂), x, (y, w)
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
    ω_guess::Number;
    u_prev = nothing,
    x0 = nothing,
    howmany::Integer = 4,
    F = nothing,
    tol::Real = 1e-8,
    accept_overlap::Real = 0.9,
)
    σ = ω_guess^2
    F === nothing && (F = lu(system_matrix(prob, ε, ω_guess)))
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

# The `howmany` resonances nearest ω_guess from one Arnoldi run on the factorization `F` of
# A(ω_guess); each is Rayleigh-polished, `converged` per Arnoldi.
function _resonances(prob, ε, ω_guess; F, howmany = 3, tol = 1e-8, x0 = nothing)
    σ = ω_guess^2
    n = system_size(prob)
    op = if mass_matrix_is_diagonal(prob)
        m = mass_diagonal(prob, ε)
        z -> F \ (m .* z)
    else
        M = mass(prob, ε)
        z -> F \ (M * z)
    end
    start = ComplexF64.(something(x0, _default_start(n)))
    θs, us, info =
        eigsolve(op, start, howmany, :LM, Arnoldi(; tol, krylovdim = 3howmany + 4, maxiter = 500, verbosity = 0))
    [_polished(prob, ε, σ, θs[k], us[k], k <= info.converged) for k in 1:min(howmany, length(θs))]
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
# Modal (quasinormal-mode) LDOS: the Purcell Q/V of one resonance

# M(ε) u
_mass_times(prob, ε, u) = mass_matrix_is_diagonal(prob) ? mass_diagonal(prob, ε) .* u : mass(prob, ε) * u

"""
    modal_ldos(prob, ε, r::Resonance, b) -> Float64

Single-mode approximation of the LDOS at `ω = Re ω₀`, from the resonance alone:

    Im[ (b†u)(bᵀu) / ((ω₀² − (Re ω₀)²) uᵀMu) ]  ≈  Re[(b†u)(bᵀu)/uᵀMu] · Q / (Re ω₀)²

i.e. the Purcell factor Q/V of the mode (`uᵀMu` is the quasinormal-mode normalization,
complex for leaky modes). Unlike [`ldos`](@ref) it needs no driven solve at a nearly
singular `A(Re ω₀)`, so it stays well conditioned at any Q, and it ignores the background
and other modes. See [`modal_ldos_gradient`](@ref).
"""
function modal_ldos(prob::AbstractResonanceProblem, ε, r::Resonance, b)
    u, ω₀ = r.u, r.ω
    J = dot(b, u) * (transpose(b) * u) / _bilinear_mass(prob, ε, u, u)
    imag(J / (ω₀^2 - real(ω₀)^2))
end

"""
    modal_ldos_gradient(prob, ε, r::Resonance, b; F=nothing, σ=real(r.ω))
        -> (value, g, gω₀, fallback::Bool)

Value and gradient (`δf = Re(g⋅δε)`) of [`modal_ldos`](@ref), plus the resonance gradient
`gω₀`. Eigenvector sensitivity costs one *deflated* adjoint solve

    (K − λM + Mu uᵀM) w = ∂J/∂u,    uᵀMw = 0,

which is nonsingular for a simple eigenvalue λ. It is solved by GMRES preconditioned with
the factorization `F` of `A(σ) = K − σ²M` (computed if not given; pass the one already used
for the eigensolve), with a sparse bordered-system LU as fallback (`fallback = true`).

The eigenvector derivative scales like 1/(λ − λ'), so near a mode crossing this gradient
is large and the objective is rough: that is where [`ldos`](@ref) is preferable.
"""
function modal_ldos_gradient(prob::AbstractResonanceProblem, ε, r::Resonance, b; F = nothing, σ = real(r.ω))
    ω₀ = r.ω
    λ = ω₀^2
    ωr = real(ω₀)
    u = r.u ./ sqrt(_bilinear_mass(prob, ε, r.u, r.u))          # uᵀMu = 1
    Mu = _mass_times(prob, ε, u)
    β₁, β₂ = dot(b, u), transpose(b) * u
    J = β₁ * β₂                                                    # holomorphic in u and ε
    gu = β₂ .* conj.(b) .+ β₁ .* b .- (2J) .* Mu                  # ∂J/∂u, uᵀgu = 0
    F === nothing && (F = lu(system_matrix(prob, ε, σ)))
    w, fallback = _deflated_solve(prob, ε, λ, u, Mu, gu, F)
    gλ = stiffness_vjp(prob, ε, u, u) .- λ .* mass_vjp(prob, ε, u, u)
    gJ = λ .* mass_vjp(prob, ε, w, u) .- stiffness_vjp(prob, ε, w, u) .- J .* mass_vjp(prob, ε, u, u)
    gω₀ = gλ ./ (2ω₀)
    D = 1 / (λ - ωr^2)
    # h = J·D(λ, ωr):  δh = D δJ − J D² (δλ − 2ωr δωr),  δωr = Re(gω₀⋅δε)
    c₁ = D .* gJ .- (J * D^2) .* gλ
    a = imag(2ωr * J * D^2)
    imag(J * D), -im .* c₁ .+ a .* gω₀, gω₀, fallback
end

"""
    refine_resonance(prob, ε, r::Resonance, F; steps=2, newton=2) -> Resonance

Polish an eigenpair to round-off using an existing factorization `F` of `A(σ)`: `steps`
shift-invert (inverse) iterations `u ← F \\ (M u)`, then up to `newton` Newton corrections

    (K − λM + Mu uᵀM) δ = −(K − λM) u,    u ← u + δ,    λ ← uᵀKu / uᵀMu,

solved like the adjoint of [`modal_ldos_gradient`](@ref) (GMRES preconditioned by `F`). Inverse
iteration alone contracts by ≈ |λ − σ²|/|λ' − σ²| per step and stalls when another mode λ' is
closer to the shift than λ (σ = target ω under `:nearest`). The Newton step converges
quadratically from any shift. It stops once the relative residual is below 1e-13.
Eigenvalue-only objectives do not need this; eigenvector-dependent ones
([`modal_ldos`](@ref)) do: an eigenvector accurate to 1e-8 makes the objective noisy at the
1e-8 level, which finite differences amplify to 1e-4.
"""
function refine_resonance(prob::AbstractResonanceProblem, ε, r::Resonance, F; steps::Integer = 2, newton::Integer = 2)
    u = r.u
    for _ in 1:steps
        u = F \ _mass_times(prob, ε, u)
        u ./= norm(u)
    end
    λ = _rayleigh(prob, ε, u)
    newton > 0 || return Resonance(sqrt(λ), u, r.converged)
    K = stiffness(prob, ε)
    for _ in 1:newton
        Mu = _mass_times(prob, ε, u)
        res = K * u .- λ .* Mu
        norm(res) <= 1e-13 * norm(K * u) && break
        s = sqrt(transpose(u) * Mu)                     # uᵀMu = 1 for the deflation
        δ, _ = _deflated_solve(prob, ε, λ, u ./ s, Mu ./ s, .-res ./ s, F)
        u = u ./ s .+ δ
        u ./= norm(u)
        λ = _rayleigh(prob, ε, u)
    end
    Resonance(sqrt(λ), u, r.converged)
end

function _deflated_solve(prob, ε, λ, u, Mu, r, F; tol = 1e-11, max_refinements = 4)
    K = stiffness(prob, ε)
    B(x) = K * x .- λ .* _mass_times(prob, ε, x) .+ Mu .* (transpose(Mu) * x)
    nr = norm(r)
    w = zero(r)
    res = copy(r)
    for _ in 1:max_refinements
        norm(res) <= tol * nr && return w, false
        rhs = F \ res
        gm = GMRES(; krylovdim = 40, maxiter = 3, tol = 1e-14 * norm(rhs), verbosity = 0)
        d, _ = linsolve(z -> F \ B(z), rhs, zero(res), gm)
        w .+= d
        res = r .- B(w)
    end
    norm(res) <= tol * nr && return w, false
    # bordered system [K − λM  Mu; (Mu)ᵀ 0] [w; s] = [r; 0]
    n = length(u)
    A = stiffness(prob, ε) - λ * mass(prob, ε)
    Mus = sparse(reshape(Mu, n, 1))
    Bd = [A Mus; transpose(Mus) spzeros(ComplexF64, 1, 1)]
    (lu(Bd) \ [r; zero(eltype(r))])[1:n], true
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
# Sparse factorization used by ShiftedSolver: (A, previous factorization or nothing) -> F
# with F \\ r. The previous one is reused for its symbolic analysis (A's pattern is fixed).
_umfpack(A, F) = F isa SparseArrays.UMFPACK.UmfpackLU ? lu!(F, A) : lu(A)
const _FACTORIZE = Ref{Any}(_umfpack)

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

_normest1(A::SparseMatrixCSC) = maximum(sum(abs, view(A.nzval, nzrange(A, j))) for j in 1:size(A, 2))

function _backward_error(A, x, r, nA)
    res = norm(A * x - r, 1)
    res / (nA * norm(x, 1) + norm(r, 1))
end

# A(σ)⁻¹, plus, with a known resonance (λ₀ = ω₀², u) near σ, the change of its pole term
# u uᵀ/((λ₀ − z²) uᵀMu) from σ to ω: the near-singular direction of A(ω) at high Q is then
# exact and the refinement converges in a few solves (one solve per application, as before).
function _preconditioner(S::ShiftedSolver, ω)
    S.mode === nothing && return r -> S.F \ r
    λ₀, u, uMu = S.mode
    γ = (1 / (λ₀ - ω^2) - 1 / (λ₀ - S.σ^2)) / uMu
    r -> (S.F \ r) .+ (γ * (transpose(u) * r)) .* u
end

"""
    solve(S::ShiftedSolver, ω, r; x0=nothing) -> x  with  A(ω) x = r

`x0`: an optional guess. It is returned as is if it already meets the backward-error
target; otherwise the refinement starts from it or from `A(σ)⁻¹r`, whichever is closer.
"""
function solve(S::ShiftedSolver, ω::Number, r::AbstractVector; x0 = nothing)
    if ω == S.σ
        S.stats[:direct] += 1
        return S.F \ r
    end
    A = system_matrix(S.prob, S.ε, ω)
    nA = _normest1(A)
    pc = _preconditioner(S, ω)
    if x0 !== nothing
        e0 = _backward_error(A, x0, r, nA)
        e0 <= S.backward_tol && (S.stats[:gmres] += 1; return collect(x0))
    end
    x = pc(r)
    x0 !== nothing && e0 < _backward_error(A, x, r, nA) && (x = collect(x0))
    for _ in 1:(S.max_refinements)
        _backward_error(A, x, r, nA) <= S.backward_tol && (S.stats[:gmres] += 1; return x)
        res = r - A * x
        rhs = pc(res)
        # each correction only needs a few digits: the outer loop re-checks the backward error.
        # KrylovKit's `tol` is absolute: make it relative to this correction's rhs
        gm = GMRES(; krylovdim = 30, maxiter = 2, tol = 1e-4 * norm(rhs), verbosity = 0)
        d, _ = linsolve(z -> pc(A * z), rhs, zero(res), gm)
        x .+= d
    end
    _backward_error(A, x, r, nA) <= S.backward_tol && (S.stats[:gmres] += 1; return x)
    S.stats[:refactor] += 1
    _FACTORIZE[](A, nothing) \ r
end
