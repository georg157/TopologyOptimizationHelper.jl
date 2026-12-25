# A problem restricted to symmetric fields: the same answers from a fraction of the unknowns.

"""
    SymmetryReduced(prob, P)

A problem restricted to fields that are invariant under a symmetry group of the grid, the
material and the source. `P` (unknowns × orbits) copies one value per orbit to all its
unknowns: 0/1 for the scalar physics (`symmetry_map` over the whole grid), ±1 for
vector fields, whose components change sign or places (`Maxwell3D`). The
reduced operator `PᵀKP − ω² diag(|P|ᵀm(ε))` is again complex symmetric with a diagonal mass
matrix, and it is the exact restriction of the full one to the invariant fields, because the
full operator commutes with the symmetries:

- LDOS of an invariant source `b`: `Im(b†A⁻¹b) = Im(b̂†Â⁻¹b̂)` with `b̂ = Pᵀb`;
- resonances: exactly the modes of the full problem that an invariant source can excite;
- `uᵀMu` and all gradients with respect to the (full-grid) `ε` carry over unchanged.

Mirror symmetries in x and y make the systems 4× smaller (with `:c4` 8×; N-fold rotation and a mirror 2N×; three mirrors in 3D 8×),
so factorizations are roughly an order of magnitude cheaper, and modes of the other symmetry
classes, which an invariant source cannot excite anyway, can no longer cross the tracked mode.
`CavityProblem` uses it automatically, with those of the design's symmetries that the background and the source share. It works for
every wave type of the package; a new one needs a diagonal mass and a stiffness that is fixed or a `LinearMatrix`. `ε` keeps its
full-grid length; fields are reduced vectors, expanded by [`expand_field`](@ref).
"""
struct SymmetryReduced{F <: AbstractResonanceProblem} <: AbstractResonanceProblem
    full::F
    P::SparseMatrixCSC{Float64, Int}
    P2::SparseMatrixCSC{Float64, Int}   # P .^ 2 (orbit membership)
    K::SparseMatrixCSC{ComplexF64, Int}          # the reduced K, if it is fixed ...
    stiffness_map::Union{Nothing, LinearMatrix}  # ... and else its map K(ε)
    multiplicity::Vector{Float64}       # Σ P² per orbit (orbit size)
    mass::Union{Nothing, LinearMatrix}  # the reduced M(ε) map, for an M that is not diagonal
end

function SymmetryReduced(prob::AbstractResonanceProblem, P::SparseMatrixCSC)
    size(P, 1) == system_size(prob) || throw(DimensionMismatch("P must have one row per unknown"))
    P = sparse(Float64.(P))
    size_of_orbits = vec(sum(abs2, P; dims = 1))
    if prob isa Maxwell3D        # the full K and M are not kept: they are several times larger than the reduced ones
        Kf, Mf = _matrices_uncached(prob)
        M = _reduced_linear_stiffness(Mf, P; also = transpose(P) * Kf * P)
        K = _on_pattern(transpose(P) * Kf * P, M.pattern)
        return SymmetryReduced(prob, P, P .^ 2, K, nothing, size_of_orbits, M)
    end
    _can_be_reduced(prob) ||
        throw(ArgumentError("symmetry reduction needs a diagonal mass and a stiffness that is fixed or a LinearMatrix"))
    L = fixed_stiffness(prob) ? nothing : _reduced_linear_stiffness(_linear_stiffness(prob), P)
    K = L === nothing ? sparse(transpose(P) * stiffness(prob, nothing) * P) : spzeros(ComplexF64, 0, 0)
    SymmetryReduced(prob, P, P .^ 2, K, L, size_of_orbits, nothing)
end

_can_be_reduced(p::AbstractResonanceProblem) =
    p isa Maxwell3D || mass_matrix_is_diagonal(p) && (fixed_stiffness(p) || _linear_stiffness(p) !== nothing)

# PᵀK(ε)P as a map of θ: each row of P has at most one ±1, so the full entry (i, j) goes to
# the orbits (o_i, o_j) with sign s_i s_j
function _reduced_linear_stiffness(L::LinearMatrix, P; also = spzeros(size(P, 2), size(P, 2)))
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
    LinearMatrix(size(P, 2), rows, cols, coef, vals, size(Φ, 2); also)
end

parameter_length(p::SymmetryReduced) = parameter_length(p.full)
system_size(p::SymmetryReduced) = size(p.P, 2)
fixed_stiffness(p::SymmetryReduced) = fixed_stiffness(p.full)
_has_static_fields(p::SymmetryReduced) = _has_static_fields(p.full)
stiffness(p::SymmetryReduced, ε) =
    p.stiffness_map === nothing ? p.K : _assemble(p.stiffness_map, _stiffness_coefficients(p, ε))
_linear_stiffness(p::SymmetryReduced) = p.stiffness_map
_stiffness_coefficients(p::SymmetryReduced, ε) = _stiffness_coefficients(p.full, ε)
_coefficients_vjp(p::SymmetryReduced, ε, gθ) = _coefficients_vjp(p.full, ε, gθ)
mass(p::SymmetryReduced, ε) =
    p.mass === nothing ? spdiagm(0 => mass_diagonal(p, ε)) : _assemble(p.mass, _mass_coefficients(p, ε))
_linear_mass(p::SymmetryReduced) = p.mass
_mass_coefficients(p::SymmetryReduced, ε) = _mass_coefficients(p.full, ε)
_mass_coefficients_vjp(p::SymmetryReduced, ε, g) = _mass_coefficients_vjp(p.full, ε, g)
mass_diagonal(p::SymmetryReduced, ε) = transpose(p.P2) * mass_diagonal(p.full, ε)
mass_matrix_is_diagonal(p::SymmetryReduced) = p.mass === nothing
stiffness_vjp(p::SymmetryReduced, ε, a, c) =
    fixed_stiffness(p) ? zeros(ComplexF64, length(ε)) : _linear_stiffness_vjp(p, ε, a, c)
# a diagonal mass enters aᵀMc only through a .* c, and (Pa) .* (Pc) = P²(a .* c)
mass_vjp(p::SymmetryReduced, ε, a, c) =
    p.mass === nothing ? _mass_vjp_product(p, ε, a .* c) : _bilinear_vjp(p, ε, ((0, 1, a, c),))

_mass_vjp_product(p::SymmetryReduced, ε, s) = _mass_vjp_product(p.full, ε, p.P2 * s)

_wave_speed_constant(p::SymmetryReduced) = _wave_speed_constant(p.full)
_mass_map(p::SymmetryReduced) = (B = _mass_map(p.full); B === nothing ? nothing : transpose(p.P2) * B)

# symmetric vectors: full grid <-> reduced

"""
    expand_field(prob, x) -> vector over all grid nodes

A field (solution or eigenvector) of `prob` on the full grid: `P * x` for a
[`SymmetryReduced`](@ref) problem, `x` itself otherwise.
"""
expand_field(p::SymmetryReduced, x) = p.P * x

# The reduced vector of a symmetric full-grid vector (`nothing` if it is not symmetric).
function _reduce_symmetric(p::SymmetryReduced, x)
    xr = (transpose(p.P) * x) ./ p.multiplicity
    norm(p.P * xr - x) <= 1e-12 * norm(x) ? xr : nothing
end

_source_nodes(physics::SymmetryReduced, b) = _source_nodes(physics.full, b)
