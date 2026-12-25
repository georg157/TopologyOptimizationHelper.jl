# A cavity problem: the wave equation, the design region, the source and the target frequency.

# For a `SymmetryReduced` physics the source is stored reduced (Pᵀb), and it must be symmetric. Any physics with a diagonal
# mass (scalar, TE, acoustic, elastic, Maxwell) is reduced when the design region's symmetries leave the background
# invariant and the source has a parity (±1) under each of them; vector fields transform as polar vectors.
"""
    CavityProblem(grid, design, source, ω; normalize=true, symmetry_reduction=true)
    CavityProblem(physics, design, source, ω; normalize=true, symmetry_reduction=true)

The design problem to optimize: maximize the LDOS of `source` at the frequency `ω`.

- `grid` or `physics`: a [`Grid`](@ref) selects [`ScalarHelmholtz`](@ref); pass another wave equation in its place.
- `design`: a [`DesignRegion`](@ref).
- `source`: a vector on the full grid, for example from `point_source`.
- `ω`: the target frequency.
- `normalize`: divide the LDOS by that of the same source in vacuum.
- `symmetry_reduction`: solve only for the fields with the source's symmetry, if the design region, the background
  and the source allow it. The results are the same up to round-off, and each solve is several times cheaper.
"""
struct CavityProblem{P <: AbstractResonanceProblem, D <: DesignRegion, C <: Union{Nothing, Condensed}}
    physics::P
    design::D
    source::Vector{ComplexF64}
    ω::Float64
    ldos_scale::Float64
    near_field::Union{Nothing, Float64}      # of the source, see `Solve.near_field`
    condensed::C          # the same problem on the design's unknowns only, see `condense`
end
CavityProblem(physics::AbstractResonanceProblem, design::DesignRegion, source, ω, ldos_scale, near_field = nothing) =
    CavityProblem(physics, design, source, ω, ldos_scale, near_field, nothing)

"""
    condense(problem::CavityProblem; tol=1e-10) -> CavityProblem

The same problem with everything outside the design eliminated once ([`Condensed`](@ref)), so
that every step of the optimizers factorizes only the unknowns the design touches. LDOS and
gradient agree with the full problem to about 1e-7 or better. The set-up costs about ten
factorizations of the full problem and as many solves per unknown on the rim of the design.

The optimizers and [`PoleObjective`](@ref) do this themselves. Call it to share one set-up
between several runs of the same problem; a condensed problem is returned as is.
"""
function condense(c::CavityProblem; tol::Real = 1e-10)
    c.condensed === nothing || return c
    q = Condensed(c.physics, c.design, c.ω, _transit_width(c.design), c.source; tol)
    CavityProblem(c.physics, c.design, c.source, c.ω, c.ldos_scale, c.near_field, q)
end

function CavityProblem(
    physics::AbstractResonanceProblem,
    design::DesignRegion,
    b,
    ω::Real;
    normalize::Bool = true,
    symmetry_reduction::Bool = true,
)
    _check_frequency(ω)
    b = ComplexF64.(vec(b))
    all(isfinite, b) && any(!iszero, b) || throw(ArgumentError("the source must be finite and not zero everywhere"))
    _check_outside_pml(physics, design, b, ω)
    symmetry_reduction && (physics = _symmetry_reduced(physics, design, b))
    nb = physics isa SymmetryReduced ? system_size(physics.full) : system_size(physics)
    length(b) == nb || throw(DimensionMismatch("source length $(length(b)) ≠ $nb unknowns"))
    if physics isa SymmetryReduced
        _reduce_symmetric(physics, b) === nothing &&
            throw(ArgumentError("the source is not invariant under the symmetry of the reduced problem"))
        b = ComplexF64.(transpose(physics.P) * b)
    end
    ε = _vacuum(physics)
    F = _factor(system_matrix(physics, ε, ω))
    v = F \ b
    z, dz = dot(b, v), _bilinear_mass(physics, ε, isreal(b) ? v : F \ conj(b), v)
    CavityProblem(physics, design, b, Float64(ω), normalize ? imag(z) : 1.0, near_field(physics, ω, z, dz))
end

# The design and the source must lie in the physical region, never in the PML; closer than
# a quarter vacuum wavelength they couple to it evanescently, which is worth a warning.
function _check_outside_pml(physics, design, b, ω)
    d = vec(pml_distance(design.grid))
    sd = d[design.indices]
    any(<(0), sd) && throw(ArgumentError("the design region overlaps the PML"))
    w = _source_nodes(physics, b)
    ss = w === nothing ? Float64[] : d[w .> 0]
    any(<(0), ss) && throw(ArgumentError("the source lies in the PML"))
    gap = minimum([sd; ss]; init = Inf)
    gap < π / 2ω &&
        @warn "The design region or source is $(round(gap; sigdigits = 2)) from the PML, under a quarter wavelength ($(round(π / 2ω; sigdigits = 2)))."
    nothing
end

# The physics restricted to the fields with the symmetry of the source. Of all products of the design's symmetries, those that move the
# grid and the background onto themselves and the source onto ± itself are the symmetries of the field.
function _symmetry_reduced(physics::AbstractResonanceProblem, design, b)
    (isempty(design.symmetry) || physics isa SymmetryReduced) && return physics
    _can_be_reduced(physics) || return physics
    unknowns = _unknowns(physics)
    unknowns !== nothing && length(b) == length(unknowns[1]) || return physics
    g, ε = design.grid, design.ε_background
    node_images, images = _images(_points(g), zeros(Int, length(g))), _images(unknowns...)
    D = length(unknowns[1][1])
    given = [_symmetry_matrix(s, D) for s in design.symmetry]
    kept, maps = empty(given), Function[]
    for Q in [given; _products(given, D)]
        _contains(_products(kept, D), Q) && continue
        image = images(Q)
        parity = _parity(b, image)
        parity == 0 && continue
        moved, nodes = image.(1:length(b)), first.(node_images(Q).(1:length(g)))
        (any(==(0), nodes) || any(==(0), first.(moved))) && continue
        norm(ε[nodes] - ε) <= 1e-12 * norm(ε) || continue
        push!(kept, Q)
        push!(maps, i -> (moved[i][1], parity * moved[i][2]))
    end
    if isempty(kept)
        @info "Solving on the full grid: the source or the background shares none of the design's symmetries."
        return physics
    end
    SymmetryReduced(physics, signed_orbit_map(length(b), maps))
end

# ±1 if the image of the source is ± the source, 0 otherwise
function _parity(b, image)
    tolerance = 1e-12 * norm(b)
    sources = findall(!iszero, b)
    is(χ) =
        all(sources) do i
            j, sign = image(i)
            j != 0 && abs(b[j] - χ * sign * b[i]) <= tolerance
        end
    is(1) ? 1 : is(-1) ? -1 : 0
end

# ScalarHelmholtz with the PML evaluated at ω
function CavityProblem(g::Grid, design::DesignRegion, b, ω::Real; kw...)
    _check_frequency(ω)
    CavityProblem(ScalarHelmholtz(g; ω_pml = ω), design, b, ω; kw...)
end

_check_frequency(ω) = 0 < ω < Inf || throw(ArgumentError("the frequency ω must be positive and finite, got $ω"))

# The widest half-width a mode of the design region can have: Γ_t = 1/(n D), the inverse time light
# takes to cross it (n = √Re ε_max, D the region's largest extent; c = 1). A cavity mode lives
# longer than one transit, 2/Γ > n D, i.e. Γ < Γ_t, or Q > ω n D / 2. Anything broader is the
# background's response to the source (or, with no dominant mode, an artifact of the one-pole
# fit, which can then even land in the upper half plane).
function _transit_width(d::DesignRegion)
    min(real(d.ε_min), real(d.ε_max)) >= 0 ||
        throw(ArgumentError("the optimizers do not support materials with a negative permittivity (metals)"))
    1 / (sqrt(real(d.ε_max)) * _extent(d.grid, d.indices))
end
