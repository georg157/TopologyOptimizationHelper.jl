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

# --------------------------------------------------------------------------------------
# Symmetry reduction

"""
    system_size(prob) -> Int

Number of unknowns of the linear systems (`size(system_matrix(prob, ε, ω), 1)`). Equal to
[`parameter_length`](@ref) unless the problem is [`SymmetryReduced`](@ref).
"""
system_size(p::AbstractResonanceProblem) = parameter_length(p)

"""
    SymmetryReduced(prob, P)

A problem restricted to fields that are invariant under a symmetry group of the grid, the
material and the source. `P` (unknowns × orbits) copies one value per orbit to all its
unknowns: 0/1 for the scalar physics ([`symmetry_map`](@ref) over the whole grid), ±1 for
vector fields, whose components change sign under a mirror ([`Maxwell3D`](@ref)). The
reduced operator `PᵀKP − ω² diag(|P|ᵀm(ε))` is again complex symmetric with a diagonal mass
matrix, and it is the exact restriction of the full one to the invariant fields, because the
full operator commutes with the symmetries:

- LDOS of an invariant source `b`: `Im(b†A⁻¹b) = Im(b̂†Â⁻¹b̂)` with `b̂ = Pᵀb`;
- resonances: exactly the modes of the full problem that an invariant source can excite;
- `uᵀMu` and all gradients with respect to the (full-grid) `ε` carry over unchanged.

Mirror symmetries in x and y make the systems 4× smaller (C4: 8×; three mirrors in 3D: 8×),
so factorizations are roughly an order of magnitude cheaper, and modes of the other symmetry
classes, which an invariant source cannot excite anyway, can no longer cross the tracked mode.
`CavityProblem` uses it automatically when the design region, the background and the source
are symmetric. `prob` needs a design-independent stiffness and a diagonal mass
(`ScalarHelmholtz`, `Maxwell3D`). `ε` keeps its full-grid length; fields are reduced
vectors, expanded by [`expand_field`](@ref).
"""
struct SymmetryReduced{F <: AbstractResonanceProblem} <: AbstractResonanceProblem
    full::F
    P::SparseMatrixCSC{Float64, Int}
    P2::SparseMatrixCSC{Float64, Int}   # P .^ 2 (orbit membership)
    K::SparseMatrixCSC{ComplexF64, Int}
    diag_idx::Vector{Int}
    multiplicity::Vector{Float64}       # Σ P² per orbit (orbit size)
end

function SymmetryReduced(prob::AbstractResonanceProblem, P::SparseMatrixCSC)
    size(P, 1) == system_size(prob) || throw(DimensionMismatch("P must have one row per unknown"))
    mass_matrix_is_diagonal(prob) || throw(ArgumentError("symmetry reduction needs a diagonal mass matrix"))
    P = sparse(Float64.(P))
    K = sparse(transpose(P) * stiffness(prob, nothing) * P)
    SymmetryReduced(prob, P, P .^ 2, K, _diagonal_positions(K), vec(sum(abs2, P; dims = 1)))
end

parameter_length(p::SymmetryReduced) = parameter_length(p.full)
system_size(p::SymmetryReduced) = size(p.P, 2)
stiffness(p::SymmetryReduced, ε) = p.K
mass(p::SymmetryReduced, ε) = spdiagm(0 => mass_diagonal(p, ε))
mass_diagonal(p::SymmetryReduced, ε) = transpose(p.P2) * mass_diagonal(p.full, ε)
mass_matrix_is_diagonal(::SymmetryReduced) = true
stiffness_vjp(p::SymmetryReduced, ε, a, c) = zeros(ComplexF64, length(ε))
mass_vjp(p::SymmetryReduced, ε, a, c) = mass_vjp(p.full, ε, p.P * a, p.P * c)

function system_matrix(p::SymmetryReduced, ε, ω)
    A = copy(p.K)
    m = mass_diagonal(p, ε)
    @inbounds for (k, j) in enumerate(p.diag_idx)
        A.nzval[j] -= ω^2 * m[k]
    end
    A
end

"""
    expand_field(prob, x) -> vector over all grid nodes

A field (solution or eigenvector) of `prob` on the full grid: `P * x` for a
[`SymmetryReduced`](@ref) problem, `x` itself otherwise.
"""
expand_field(::AbstractResonanceProblem, x) = x
expand_field(p::SymmetryReduced, x) = p.P * x

# The reduced vector of a symmetric full-grid vector (`nothing` if it is not symmetric).
function _reduce_symmetric(p::SymmetryReduced, x)
    xr = (transpose(p.P) * x) ./ p.multiplicity
    norm(p.P * xr - x) <= 1e-12 * norm(x) ? xr : nothing
end

# --------------------------------------------------------------------------------------
# Design in the stiffness: TE (H_z) polarization  −∇·(ε⁻¹∇)u − ω² u = b

# Symmetrized PML first difference along one axis: G = S′^{1/2} D S^{1/2} ((n+1) × n), so
# that −∂ₓ(c ∂ₓ) with face coefficients c is Gᵀ diag(c) G (complex symmetric). Also returns
# the face ← node averaging matrix (a wall face sees only its one neighbour).
function _first_difference(g::Grid, axis::Integer, ω_pml::Real)
    n, h = g.n[axis], g.h[axis]
    Ltot = g.L[axis] + 2g.dpml
    o = fill(1 / h, n)
    D = spdiagm(n + 1, n, -1 => -o, 0 => o)
    s(ξ) = inv(1 + im * _pml_sigma(ξ, Ltot, g) / ω_pml)
    x = (1:n) .* h
    x′ = ((0:n) .+ 0.5) .* h
    G = spdiagm(sqrt.(s.(x′))) * D * spdiagm(sqrt.(s.(x)))
    av = spdiagm(n + 1, n, -1 => fill(0.5, n), 0 => fill(0.5, n))
    av[1, 1] = 1.0
    av[n + 1, n] = 1.0
    G, av
end

function _gradient_and_average(g::Grid{N}, ω_pml) where {N}
    # stack the per-axis differences (faces of each axis) with x fastest in every block
    blocks = map(1:N) do axis
        G1, a1 = _first_difference(g, axis, ω_pml)
        Is = [sparse(1.0I, n, n) for n in g.n]
        reduce(kron, [a == axis ? G1 : Is[a] for a in N:-1:1]),
        reduce(kron, [a == axis ? sparse(a1) : Is[a] for a in N:-1:1])
    end
    reduce(vcat, first.(blocks)), reduce(vcat, last.(blocks))
end

"""
    ScalarWave(grid; ω_pml, coefficient, mass)

Scalar wave equation with the material field `ε` in both terms:
`−∇·(c(ε)∇)u − ω² m(ε) u = b`. `coefficient` and `mass` are `(f, f′)` pairs of functions of
one (complex) node value; `c` is averaged over the two nodes of each cell face. Then
`K(ε) = Gᵀ diag(c̄(ε)) G` with the symmetrized PML difference `G`, and `M = diag(m(ε))`, both
complex symmetric. Special cases: [`TEHelmholtz`](@ref) (c = 1/ε, m = 1) and
[`AcousticHelmholtz`](@ref) (c = 1/ρ, m = 1/κ); `c = 1, m = ε` is the same operator as
[`ScalarHelmholtz`](@ref).
"""
struct ScalarWave{N, C, M} <: AbstractResonanceProblem
    grid::Grid{N}
    ω_pml::Float64
    G::SparseMatrixCSC{ComplexF64, Int}       # faces × nodes
    average::SparseMatrixCSC{Float64, Int}    # faces × nodes
    coefficient::C
    massfun::M
end

ScalarWave(g::Grid; ω_pml::Real, coefficient, mass) =
    ScalarWave(g, Float64(ω_pml), _gradient_and_average(g, ω_pml)..., coefficient, mass)

parameter_length(p::ScalarWave) = length(p.grid)
_face_coefficient(p::ScalarWave, ε) = p.average * p.coefficient[1].(vec(ε))
stiffness(p::ScalarWave, ε) = transpose(p.G) * spdiagm(0 => _face_coefficient(p, ε)) * p.G
mass(p::ScalarWave, ε) = spdiagm(0 => mass_diagonal(p, ε))
mass_matrix_is_diagonal(::ScalarWave) = true
mass_diagonal(p::ScalarWave, ε) = ComplexF64.(p.massfun[1].(vec(ε)))
mass_vjp(p::ScalarWave, ε, a, c) = a .* c .* p.massfun[2].(vec(ε))
# aᵀKc = Σ_f c̄_f (Ga)_f (Gc)_f,  ∂c̄_f/∂ε_k = average[f,k] c′(ε_k)
stiffness_vjp(p::ScalarWave, ε, a, c) = (transpose(p.average) * ((p.G * a) .* (p.G * c))) .* p.coefficient[2].(vec(ε))

"""
    TEHelmholtz(grid; ω_pml)

In-plane-electric (TE, H_z) polarization in 2D, or the H field of a layered stack in 1D:
`−∇·(ε⁻¹∇)u − ω²u = b` (c = 1), a [`ScalarWave`](@ref). The design enters the stiffness: on
each cell face the coefficient is the mean of `1/ε` over its two nodes (the effective medium
for a field normal to an interface). A point source is a magnetic dipole: its LDOS is the
magnetic LDOS.
"""
TEHelmholtz(g::Grid; ω_pml::Real) =
    ScalarWave(g; ω_pml, coefficient = (e -> inv(e), e -> -inv(e)^2), mass = (e -> one(e), e -> zero(e)))

"""
    AcousticHelmholtz(grid; ω_pml, ρ_solid, κ_solid)

Pressure acoustics `−∇·(ρ⁻¹∇)p − ω²κ⁻¹p = b` in units where air has ρ = κ = 1 (so the speed
of sound is 1 and ω = 2π/λ), a [`ScalarWave`](@ref). The material field `ε` is the relative
compressibility `κ⁻¹`: air is 1 and the solid is `1/κ_solid`, so a [`DesignRegion`](@ref)
with `ε_max = 1/κ_solid` interpolates between them, and `ρ⁻¹` follows the same linear
interpolation from 1 to `1/ρ_solid`. A point source is a monopole (volume velocity).
"""
function AcousticHelmholtz(g::Grid; ω_pml::Real, ρ_solid::Real, κ_solid::Real)
    s = (1 / ρ_solid - 1) / (1 / κ_solid - 1)           # dρ⁻¹/dκ⁻¹ along the interpolation
    ScalarWave(g; ω_pml, coefficient = (e -> 1 + s * (e - 1), e -> s * one(e)), mass = (e -> e, e -> one(e)))
end
