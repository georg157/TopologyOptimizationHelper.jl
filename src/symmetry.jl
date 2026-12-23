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
