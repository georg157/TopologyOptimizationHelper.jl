# Physics-agnostic resonance-problem interface and the scalar Helmholtz implementation.
#
# Every physics module describes a linear, possibly non-Hermitian, generalized
# eigenproblem / driven problem in a material field `ε` (the "physical parameters"):
#
#     A(ε, ω) = K(ε) - ω² M(ε),       A v = b            (driven response)
#                                      K u = λ M u, λ = ω₀²  (resonances)
#
# with K and M complex *symmetric* (not Hermitian: PMLs and loss make them complex).
# Optimizer code only touches a problem through the functions below, so adding a new
# physics (acoustics, elasticity, ...) means implementing these five methods.

"""
    AbstractResonanceProblem

Interface for a physics module. Implement

- `stiffness(prob, ε)::SparseMatrixCSC`       — K(ε)
- `mass(prob, ε)::SparseMatrixCSC`            — M(ε)
- `stiffness_vjp(prob, ε, a, c)`              — ∂(aᵀK(ε)c)/∂ε (holomorphic, complex vector)
- `mass_vjp(prob, ε, a, c)`                   — ∂(aᵀM(ε)c)/∂ε
- `parameter_length(prob)`                    — length of ε

K and M must be complex symmetric (Kᵀ = K, Mᵀ = M), so left eigenvectors equal right
eigenvectors and a single adjoint solve per objective suffices.
"""
abstract type AbstractResonanceProblem end

"""
    system_matrix(prob, ε, ω) = K(ε) - ω² M(ε)

The sparsity pattern is that of `K` for every design: a diagonal mass is subtracted in place,
so entries that happen to cancel (e.g. in a uniform material) stay stored and a reused
symbolic factorization remains valid.
"""
function system_matrix(prob::AbstractResonanceProblem, ε, ω)
    K = stiffness(prob, ε)
    mass_matrix_is_diagonal(prob) || return K - ω^2 * mass(prob, ε)
    A = SparseMatrixCSC{ComplexF64, Int}(K)
    m = mass_diagonal(prob, ε)
    @inbounds for (j, k) in enumerate(_diagonal_positions(A))
        A.nzval[k] -= ω^2 * m[j]
    end
    A
end

# --------------------------------------------------------------------------------------
# Stiffness linear in a coefficient vector

# K(ε) = Σ_f θ_f(ε) K_f with fixed sparse K_f (face coefficients, cell moduli, ...). The stored
# values are nzval = Φθ, with Φ (stored entries × length θ) built once: assembly is one sparse
# mat-vec into a fixed pattern, and since aᵀKc = Σ_k nzval_k a[I_k] c[J_k], the VJP with
# respect to θ is Φᵀ(a[I] .* c[J]).
struct LinearStiffness
    pattern::SparseMatrixCSC{ComplexF64, Int}   # values unused
    I::Vector{Int}                              # row and column of each stored entry
    J::Vector{Int}
    Φ::SparseMatrixCSC{ComplexF64, Int}
end

# from triples K[rows[t], cols[t]] += vals[t] θ[coef[t]]; the diagonal is always stored
function LinearStiffness(n::Integer, rows, cols, coef, vals, nθ::Integer)
    rows, cols = [rows; 1:n], [cols; 1:n]
    coef, vals = [coef; ones(Int, n)], [ComplexF64.(vals); zeros(ComplexF64, n)]
    pattern = sparse(rows, cols, ones(ComplexF64, length(rows)), n, n)
    rv = rowvals(pattern)
    slot = similar(rows)
    for t in eachindex(rows)
        r = nzrange(pattern, cols[t])
        slot[t] = first(r) - 1 + searchsortedfirst(view(rv, r), rows[t])
    end
    J = similar(rv)
    for j in 1:n, k in nzrange(pattern, j)
        J[k] = j
    end
    LinearStiffness(pattern, copy(rv), J, sparse(slot, coef, vals, nnz(pattern), nθ))
end

_assemble(L::LinearStiffness, θ) =
    SparseMatrixCSC(size(L.pattern)..., copy(L.pattern.colptr), copy(L.pattern.rowval), L.Φ * θ)

# physics with K(ε) = Σ θ_f(ε) K_f implement these three
_linear_stiffness(::AbstractResonanceProblem) = nothing
function _stiffness_coefficients end         # (prob, ε) -> θ
function _coefficients_vjp end               # (prob, ε, ∂/∂θ) -> ∂/∂ε

_linear_stiffness_vjp(p, ε, a, c) =
    (L = _linear_stiffness(p); _coefficients_vjp(p, ε, transpose(L.Φ) * (a[L.I] .* c[L.J])))

# --------------------------------------------------------------------------------------
# PML

# σ(ξ) = σ₀ ξ² over a layer of depth d, with σ₀ chosen so that the round-trip power
# reflection at normal incidence is R:  exp(-4 ∫σ/c) = R  ⇒  σ₀ = -3 ln R / (4 d³).
pml_strength(g::Grid) = -3log(g.Rpml) / (4g.dpml^3)

function _pml_sigma(ξ, Ltot, g::Grid)
    d, σ₀ = g.dpml, pml_strength(g)
    ξ < d ? σ₀ * (d - ξ)^2 : ξ > Ltot - d ? σ₀ * (ξ - (Ltot - d))^2 : 0.0
end

"""
    second_derivative(grid, axis, ω_pml) -> SparseMatrixCSC{ComplexF64}

PML-stretched, symmetrized −∂²/∂x² along one axis with Dirichlet walls:
`S^{1/2} Dᵀ S′ D S^{1/2}`, where S = 1/(1 + iσ/ω_pml) is evaluated on nodes and S′ on
the staggered half-nodes. The similarity transform with S^{1/2} makes it complex
symmetric (the field is rescaled by S^{-1/2}, which equals 1 outside the PML).
"""
function second_derivative(g::Grid, axis::Integer, ω_pml::Real)
    n, h = g.n[axis], g.h[axis]
    Ltot = g.L[axis] + 2g.dpml
    o = fill(1 / h, n)
    D = spdiagm(n + 1, n, -1 => -o, 0 => o)
    s(ξ) = inv(1 + im * _pml_sigma(ξ, Ltot, g) / ω_pml)
    x = (1:n) .* h
    x′ = ((0:n) .+ 0.5) .* h
    sqrtS = spdiagm(sqrt.(s.(x)))
    S′ = spdiagm(s.(x′))
    sqrtS * (transpose(D) * S′ * D) * sqrtS
end

"""
    laplacian(grid, ω_pml) -> SparseMatrixCSC{ComplexF64}

Discrete −∇² with PMLs on all sides (complex symmetric), acting on `vec` of an array of
`size(grid)` (x fastest).
"""
# Σ_axes I ⊗ … ⊗ D_axis ⊗ … ⊗ I with x fastest (the last Kronecker factor), any dimension
function _axis_sum(g::Grid{N}, op) where {N}
    Is = [sparse(1.0I, n, n) for n in g.n]
    sum(1:N) do axis
        factors = [a == axis ? op(axis) : Is[a] for a in N:-1:1]
        reduce(kron, factors)
    end
end
laplacian(g::Grid, ω_pml::Real) = _axis_sum(g, axis -> second_derivative(g, axis, ω_pml))

# --------------------------------------------------------------------------------------
# Scalar Helmholtz:  −∇²u − ω² ε u = b   (out-of-plane E_z / TM in 2D; any 1D slab)

"""
    ScalarHelmholtz(grid; ω_pml)

Scalar wave equation `−∇²u − ω²ε(x)u = b` (units with c = 1, so ω = 2π/λ). This is the
E_z (TM) polarization in 2D and normal incidence on a layered stack in 1D.

The PML stretch is evaluated at the fixed frequency `ω_pml` (normally the design
frequency). This keeps K frequency-independent, so the resonance problem is a *linear*
generalized eigenproblem `K u = ω₀² diag(ε) u`.
"""
struct ScalarHelmholtz{N} <: AbstractResonanceProblem
    grid::Grid{N}
    ω_pml::Float64
    K::SparseMatrixCSC{ComplexF64, Int}
    diag_idx::Vector{Int}     # positions of the diagonal entries in K.nzval
end

function ScalarHelmholtz(g::Grid; ω_pml::Real)
    K = laplacian(g, ω_pml)
    ScalarHelmholtz(g, Float64(ω_pml), K, _diagonal_positions(K))
end

parameter_length(p::ScalarHelmholtz) = length(p.grid)
stiffness(p::ScalarHelmholtz, ε) = p.K
mass(p::ScalarHelmholtz, ε) = spdiagm(0 => vec(ε))
stiffness_vjp(p::ScalarHelmholtz, ε, a, c) = zeros(ComplexF64, length(ε))
mass_vjp(p::ScalarHelmholtz, ε, a, c) = a .* c

# A = K - ω² diag(ε) built by writing into a copy of K's nonzeros: keeps the sparsity
# pattern identical between iterations (needed for symbolic-factorization reuse).
function system_matrix(p::ScalarHelmholtz, ε, ω)
    A = copy(p.K)
    @inbounds for (k, j) in enumerate(p.diag_idx)
        A.nzval[j] -= ω^2 * ε[k]
    end
    A
end
mass_matrix_is_diagonal(::AbstractResonanceProblem) = false
mass_matrix_is_diagonal(::ScalarHelmholtz) = true
mass_diagonal(p::ScalarHelmholtz, ε) = vec(ε)

function _diagonal_positions(K::SparseMatrixCSC)
    n = size(K, 1)
    idx = zeros(Int, n)
    for j in 1:n, k in nzrange(K, j)
        K.rowval[k] == j && (idx[j] = k)
    end
    all(>(0), idx) || error("matrix has structurally missing diagonal entries")
    idx
end
