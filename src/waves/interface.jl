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

function stiffness end
function mass end
function stiffness_vjp end
function mass_vjp end
function parameter_length end

"""
    system_size(prob) -> Int

Number of unknowns of the linear systems (`size(system_matrix(prob, ε, ω), 1)`). Equal to
`parameter_length` unless the problem is `SymmetryReduced`.
"""
system_size(p::AbstractResonanceProblem) = parameter_length(p)

# Defaults of the optional parts of the interface. A wave type overrides what applies to it.
mass_matrix_is_diagonal(::AbstractResonanceProblem) = false
function mass_diagonal end                   # (prob, ε) -> the diagonal of M(ε), if it is diagonal
# Whether K is the same for every design (then the reduced K is formed once).
fixed_stiffness(::AbstractResonanceProblem) = false

# M(ε) = diag(B ε(1 − cε)): the matrix B of a physics with such a mass (`nothing` otherwise), and its c
_mass_map(::AbstractResonanceProblem) = nothing
_wave_speed_constant(::AbstractResonanceProblem) = 0.0
_compensated(ε, c) = ε * (1 - c * ε)
_compensated_slope(ε, c) = 1 - 2c * ε

expand_field(::AbstractResonanceProblem, x) = x

# Weight of the source on each grid node (nothing when the physics has no node map)
_source_nodes(physics, b) = length(b) == parameter_length(physics) ? abs.(b) : nothing

# Where the unknowns are, seen from the center of the grid, and the axis along which each is the component of a vector (0: a scalar).
# Symmetries need nothing else (grid/symmetry.jl). A wave type without a method is solved on the full grid.
_unknowns(::AbstractResonanceProblem) = nothing

"""
    system_matrix(prob, ε, ω) = K(ε) - ω² M(ε)

The sparsity pattern is that of `K` for every design: a diagonal mass is subtracted in place,
so entries that happen to cancel (e.g. in a uniform material) stay stored and a reused
symbolic factorization remains valid.
"""
function system_matrix(prob::AbstractResonanceProblem, ε, ω)
    K = stiffness(prob, ε)
    L = _linear_mass(prob)
    if L !== nothing
        return SparseMatrixCSC(
            size(K)...,
            copy(K.colptr),
            copy(K.rowval),
            K.nzval .- ω^2 .* (L.Φ * _mass_coefficients(prob, ε)),
        )
    end
    mass_matrix_is_diagonal(prob) || return K - ω^2 * mass(prob, ε)
    A = SparseMatrixCSC{ComplexF64, Int}(K)
    m = mass_diagonal(prob, ε)
    @inbounds for (j, k) in enumerate(_diagonal_positions(A))
        A.nzval[k] -= ω^2 * m[j]
    end
    A
end

function _diagonal_positions(K::SparseMatrixCSC)
    n = size(K, 1)
    idx = zeros(Int, n)
    for j in 1:n, k in nzrange(K, j)
        K.rowval[k] == j && (idx[j] = k)
    end
    all(>(0), idx) || error("matrix has structurally missing diagonal entries")
    idx
end

# ∂(aᵀMc)/∂ε for a diagonal M, given only s = a .* c
_mass_vjp_product(prob, ε, s) = mass_vjp(prob, ε, s, ones(ComplexF64, length(s)))

# ∂/∂ε of Σ_t (α_t a_tᵀK c_t + β_t a_tᵀM c_t) over terms t = (α, β, a, c): a diagonal M needs
# only Σβ a.*c, and a K linear in θ only Σα a[I].*c[J], so one VJP of each covers all terms.
function _bilinear_vjp(prob::AbstractResonanceProblem, ε, terms)
    B = _linear_mass(prob)
    if B !== nothing        # K is fixed
        w = sum(β .* view(a, B.I) .* view(c, B.J) for (_, β, a, c) in terms)
        return _mass_coefficients_vjp(prob, ε, transpose(B.Φ) * w)
    end
    L = _linear_stiffness(prob)
    if !mass_matrix_is_diagonal(prob) || (!fixed_stiffness(prob) && L === nothing)
        return sum(α .* stiffness_vjp(prob, ε, a, c) .+ β .* mass_vjp(prob, ε, a, c) for (α, β, a, c) in terms)
    end
    s = zeros(ComplexF64, system_size(prob))
    for (α, β, a, c) in terms
        iszero(β) || (s .+= β .* a .* c)
    end
    g = _mass_vjp_product(prob, ε, s)
    if !fixed_stiffness(prob)
        w = zeros(ComplexF64, length(L.I))
        for (α, β, a, c) in terms
            iszero(α) || (w .+= α .* view(a, L.I) .* view(c, L.J))
        end
        g = g .+ _coefficients_vjp(prob, ε, transpose(L.Φ) * w)
    end
    g
end

# Whether the source also excites static fields, a pole of bᵀA⁻¹b at ω = 0 (Maxwell: K has the gradients as null space)
_has_static_fields(::AbstractResonanceProblem) = false
