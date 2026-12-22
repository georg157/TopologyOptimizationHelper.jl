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
    lin::Union{Nothing, LinearStiffness}  # the reduced K(ε) map, for a design-dependent K
    diag_idx::Vector{Int}
    multiplicity::Vector{Float64}       # Σ P² per orbit (orbit size)
end

# Whether K is the same for every design (then the reduced K is formed once).
fixed_stiffness(::AbstractResonanceProblem) = false
fixed_stiffness(::ScalarHelmholtz) = true

function SymmetryReduced(prob::AbstractResonanceProblem, P::SparseMatrixCSC)
    size(P, 1) == system_size(prob) || throw(DimensionMismatch("P must have one row per unknown"))
    mass_matrix_is_diagonal(prob) || throw(ArgumentError("symmetry reduction needs a diagonal mass matrix"))
    P = sparse(Float64.(P))
    L = fixed_stiffness(prob) ? nothing : _reduced_linear_stiffness(_linear_stiffness(prob), P)
    K = if L !== nothing
        _assemble(L, _stiffness_coefficients(prob, ones(ComplexF64, parameter_length(prob))))
    else    # with a design-dependent K this is only its sparsity pattern
        sparse(transpose(P) * _stiffness_uncached(prob, ones(ComplexF64, parameter_length(prob))) * P)
    end
    SymmetryReduced(prob, P, P .^ 2, K, L, _diagonal_positions(K), vec(sum(abs2, P; dims = 1)))
end

# K(ε) for a one-off use, without filling a cache (Maxwell3D keeps only its curl)
_stiffness_uncached(prob, ε) = stiffness(prob, ε)

# PᵀK(ε)P as a map of θ: each row of P has at most one ±1, so the full entry (i, j) goes to
# the orbits (o_i, o_j) with sign s_i s_j
_reduced_linear_stiffness(::Nothing, P) = nothing
function _reduced_linear_stiffness(L::LinearStiffness, P)
    orbit, sign = zeros(Int, size(P, 1)), zeros(size(P, 1))
    for o in 1:size(P, 2), k in nzrange(P, o)
        orbit[rowvals(P)[k]], sign[rowvals(P)[k]] = o, nonzeros(P)[k]
    end
    rows, cols, coef, vals = Int[], Int[], Int[], ComplexF64[]
    Φ = L.Φ
    for f in 1:size(Φ, 2), k in nzrange(Φ, f)
        e = rowvals(Φ)[k]
        i, j = L.I[e], L.J[e]
        (orbit[i] == 0 || orbit[j] == 0) && continue
        push!(rows, orbit[i])
        push!(cols, orbit[j])
        push!(coef, f)
        push!(vals, sign[i] * sign[j] * nonzeros(Φ)[k])
    end
    LinearStiffness(size(P, 2), rows, cols, coef, vals, size(Φ, 2))
end

parameter_length(p::SymmetryReduced) = parameter_length(p.full)
system_size(p::SymmetryReduced) = size(p.P, 2)
fixed_stiffness(p::SymmetryReduced) = fixed_stiffness(p.full)
stiffness(p::SymmetryReduced, ε) =
    fixed_stiffness(p) ? p.K :
    p.lin === nothing ? _reduced_stiffness(p, ε) : _assemble(p.lin, _stiffness_coefficients(p, ε))
_linear_stiffness(p::SymmetryReduced) = p.lin
_stiffness_coefficients(p::SymmetryReduced, ε) = _stiffness_coefficients(p.full, ε)
_coefficients_vjp(p::SymmetryReduced, ε, gθ) = _coefficients_vjp(p.full, ε, gθ)
mass(p::SymmetryReduced, ε) = spdiagm(0 => mass_diagonal(p, ε))
mass_diagonal(p::SymmetryReduced, ε) = transpose(p.P2) * mass_diagonal(p.full, ε)
mass_matrix_is_diagonal(::SymmetryReduced) = true
stiffness_vjp(p::SymmetryReduced, ε, a, c) =
    fixed_stiffness(p) ? zeros(ComplexF64, length(ε)) :
    p.lin === nothing ? stiffness_vjp(p.full, ε, p.P * a, p.P * c) : _linear_stiffness_vjp(p, ε, a, c)
# a diagonal mass enters aᵀMc only through a .* c, and (Pa) .* (Pc) = P²(a .* c)
mass_vjp(p::SymmetryReduced, ε, a, c) = _mass_vjp_product(p, ε, a .* c)

# ∂(aᵀMc)/∂ε for a diagonal M, given only s = a .* c
_mass_vjp_product(prob, ε, s) = mass_vjp(prob, ε, s, ones(ComplexF64, length(s)))
_mass_vjp_product(p::SymmetryReduced, ε, s) = _mass_vjp_product(p.full, ε, p.P2 * s)

# ∂/∂ε of Σ_t (α_t a_tᵀK c_t + β_t a_tᵀM c_t) over terms t = (α, β, a, c): a diagonal M needs
# only Σβ a.*c, and a K linear in θ only Σα a[I].*c[J], so one VJP of each covers all terms.
function _bilinear_vjp(prob::AbstractResonanceProblem, ε, terms)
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

# PᵀK(ε)P written into the fixed pattern p.K (a product could drop entries that cancel)
function _reduced_stiffness(p::SymmetryReduced, ε)
    Kr = transpose(p.P) * stiffness(p.full, ε) * p.P
    Kr.colptr == p.K.colptr && rowvals(Kr) == rowvals(p.K) && return Kr
    K = copy(p.K)
    fill!(K.nzval, 0)
    rows = rowvals(Kr)
    for j in 1:size(Kr, 2), k in nzrange(Kr, j)
        K[rows[k], j] = nonzeros(Kr)[k]
    end
    K
end

function system_matrix(p::SymmetryReduced, ε, ω)
    A = SparseMatrixCSC{ComplexF64, Int}(stiffness(p, ε))
    m = mass_diagonal(p, ε)
    @inbounds for (k, j) in enumerate(p.diag_idx)
        A.nzval[j] -= ω^2 * m[k]
    end
    A
end

# M(ε) = diag(Bε): the matrix B of a physics whose mass is linear in ε (`nothing` otherwise)
_mass_map(::AbstractResonanceProblem) = nothing
_mass_map(p::ScalarHelmholtz) = sparse(1.0I, length(p.grid), length(p.grid))
_mass_map(p::SymmetryReduced) = (B = _mass_map(p.full); B === nothing ? nothing : transpose(p.P2) * B)

# A physics with a fixed K and a linear mass restricted to some unknowns: small enough that
# nothing in an optimizer step scales with the grid but the vector ε itself
struct Restricted <: AbstractResonanceProblem
    K::SparseMatrixCSC{ComplexF64, Int}
    B::SparseMatrixCSC{ComplexF64, Int}
end
function _restrict(p::AbstractResonanceProblem, keep)
    # K(ε) = Σ θ_f(ε) K_f: keeping some unknowns is a (trivial) symmetry reduction
    mass_matrix_is_diagonal(p) && _linear_stiffness(p) !== nothing && return _keep(p, keep)
    B = fixed_stiffness(p) ? _mass_map(p) : nothing
    B === nothing && return nothing
    Restricted(stiffness(p, ones(ComplexF64, parameter_length(p)))[keep, keep], B[keep, :])
end
_keep(p::SymmetryReduced, keep) = SymmetryReduced(p.full, p.P[:, keep])
_keep(p, keep) = SymmetryReduced(p, sparse(1.0I, system_size(p), system_size(p))[:, keep])
parameter_length(p::Restricted) = size(p.B, 2)
system_size(p::Restricted) = size(p.K, 1)
fixed_stiffness(::Restricted) = true
stiffness(p::Restricted, ε) = p.K
mass_matrix_is_diagonal(::Restricted) = true
mass_diagonal(p::Restricted, ε) = p.B * vec(ε)
mass(p::Restricted, ε) = spdiagm(0 => mass_diagonal(p, ε))
stiffness_vjp(p::Restricted, ε, a, c) = zeros(ComplexF64, length(ε))
mass_vjp(p::Restricted, ε, a, c) = transpose(p.B) * (a .* c)

"""
    signed_orbit_map(n, maps) -> P (n × orbits, entries ±1)

Orbit map of the vectors `x` (length `n`) invariant under the given linear maps. Each map is a
function `i -> (j, s)`: it sends unknown `i` to unknown `j` with sign `s` (`x_j = s x_i` for
an invariant `x`). Unknowns forced to zero (`x_i = −x_i` around an orbit) belong to no orbit.
Used for [`SymmetryReduced`](@ref) problems with mirror parities and vector fields.
"""
function signed_orbit_map(n::Integer, maps)
    parent, sgn, zero_ = collect(1:n), ones(Int, n), falses(n)
    function find(i)
        s = 1
        while parent[i] != i
            s *= sgn[i]
            i = parent[i]
        end
        i, s
    end
    for m in maps, i in 1:n
        j, s = m(i)
        (ri, si), (rj, sj) = find(i), find(j)
        if ri == rj
            si * s != sj && (zero_[ri] = true)            # x = −x: the orbit vanishes
        else
            lo, hi = min(ri, rj), max(ri, rj)
            # x_j = s x_i, x_i = si x_ri, x_j = sj x_rj  ⇒  x_rj = si s sj x_ri
            parent[hi] = lo
            sgn[hi] = si * s * sj
            zero_[lo] |= zero_[hi]
        end
    end
    roots = [find(i) for i in 1:n]
    col = zeros(Int, n)
    norb = 0
    for i in 1:n
        if roots[i][1] == i && !zero_[i]
            norb += 1
            col[i] = norb
        end
    end
    rows = [i for i in 1:n if col[roots[i][1]] > 0]
    sparse(rows, [col[roots[i][1]] for i in rows], Float64[roots[i][2] for i in rows], n, norb)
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
    lin::LinearStiffness                      # K = Σ_f c̄_f G_fᵀG_f
end

function ScalarWave(g::Grid; ω_pml::Real, coefficient, mass)
    G, average = _gradient_and_average(g, ω_pml)
    # K[i, j] += G[f, i] G[f, j] c̄_f for the two nodes of each face
    Gt = sparse(transpose(G))
    rows, cols, coef, vals = Int[], Int[], Int[], ComplexF64[]
    for f in 1:size(Gt, 2), k in nzrange(Gt, f), l in nzrange(Gt, f)
        push!(rows, rowvals(Gt)[k])
        push!(cols, rowvals(Gt)[l])
        push!(coef, f)
        push!(vals, nonzeros(Gt)[k] * nonzeros(Gt)[l])
    end
    lin = LinearStiffness(size(G, 2), rows, cols, coef, vals, size(G, 1))
    ScalarWave(g, Float64(ω_pml), G, average, coefficient, mass, lin)
end

parameter_length(p::ScalarWave) = length(p.grid)
_face_coefficient(p::ScalarWave, ε) = p.average * p.coefficient[1].(vec(ε))
stiffness(p::ScalarWave, ε) = _assemble(p.lin, _face_coefficient(p, ε))
_linear_stiffness(p::ScalarWave) = p.lin
_stiffness_coefficients(p::ScalarWave, ε) = _face_coefficient(p, ε)
# ∂c̄_f/∂ε_k = average[f,k] c′(ε_k)
_coefficients_vjp(p::ScalarWave, ε, gθ) = (transpose(p.average) * gθ) .* p.coefficient[2].(vec(ε))
mass(p::ScalarWave, ε) = spdiagm(0 => mass_diagonal(p, ε))
mass_matrix_is_diagonal(::ScalarWave) = true
mass_diagonal(p::ScalarWave, ε) = ComplexF64.(p.massfun[1].(vec(ε)))
mass_vjp(p::ScalarWave, ε, a, c) = a .* c .* p.massfun[2].(vec(ε))
stiffness_vjp(p::ScalarWave, ε, a, c) = _linear_stiffness_vjp(p, ε, a, c)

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
