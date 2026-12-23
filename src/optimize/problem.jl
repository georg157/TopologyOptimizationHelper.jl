# A cavity problem: the wave equation, the design region, the source and the target frequency.

"""
    CavityProblem(physics, design, source, ω; normalize=true, symmetry_reduction=true)

Everything needed to evaluate a cavity design:
`physics` (an [`AbstractResonanceProblem`](@ref)), a [`DesignRegion`](@ref), the source
vector `b`, and the target frequency `ω`. With `normalize=true` LDOS values are reported
as enhancements over the vacuum LDOS of the same source.

`source` is given on the full grid. For a [`SymmetryReduced`](@ref) `physics` it is stored
reduced (`Pᵀb`), and it must be symmetric. Any physics with a diagonal mass (scalar, TE,
acoustic, elastic, Maxwell) is reduced automatically (`symmetry_reduction=true`) when the
design region's symmetries leave the background invariant and the source has a parity (±1)
under each of them; vector fields transform as polar vectors.
"""
struct CavityProblem{P <: AbstractResonanceProblem, D <: DesignRegion, C <: Union{Nothing, Condensed}}
    physics::P
    design::D
    source::Vector{ComplexF64}
    ω::Float64
    ldos_scale::Float64
    condensed::C          # the same problem on the design's unknowns only, see `condense`
end
CavityProblem(physics::AbstractResonanceProblem, design::DesignRegion, source, ω, ldos_scale) =
    CavityProblem(physics, design, source, ω, ldos_scale, nothing)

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
    CavityProblem(c.physics, c.design, c.source, c.ω, c.ldos_scale, q)
end

function CavityProblem(
    physics::AbstractResonanceProblem,
    design::DesignRegion,
    b,
    ω::Real;
    normalize::Bool = true,
    symmetry_reduction::Bool = true,
)
    b = ComplexF64.(vec(b))
    _check_outside_pml(physics, design, b, ω)
    symmetry_reduction && (physics = _symmetry_reduced(physics, design, b))
    nb = physics isa SymmetryReduced ? system_size(physics.full) : system_size(physics)
    length(b) == nb || throw(DimensionMismatch("source length $(length(b)) ≠ $nb unknowns"))
    if physics isa SymmetryReduced
        _reduce_symmetric(physics, b) === nothing &&
            throw(ArgumentError("the source is not invariant under the symmetry of the reduced problem"))
        b = ComplexF64.(transpose(physics.P) * b)
    end
    scale = normalize ? vacuum_ldos(physics, ω, b) : 1.0
    CavityProblem(physics, design, b, Float64(ω), scale)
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

# The physics restricted to the symmetric fields when the design's symmetries leave the
# background invariant and the source has a parity (±1) under each of them.
function _symmetry_reduced(physics::AbstractResonanceProblem, design, b)
    sym = design.symmetry
    (isempty(sym) || physics isa SymmetryReduced || !mass_matrix_is_diagonal(physics)) && return physics
    hasmethod(_orbits, Tuple{typeof(physics), Any, Any}) || return physics
    invariant(P, x) = norm(P * ((transpose(P) * x) ./ vec(sum(abs2, P; dims = 1))) - x) <= 1e-12 * norm(x)
    g = design.grid
    invariant(symmetry_map(g, trues(size(g)), sym), ComplexF64.(vec(design.ε_background))) || return physics
    parity(s) = something(findfirst(χ -> invariant(_orbits(physics, (s,), (χ,)), b), (1, -1)), 0)
    k = map(parity, sym)
    if any(iszero, k)
        @info "Solving on the full grid: the source has no parity under $(sym)."
        return physics
    end
    SymmetryReduced(physics, _orbits(physics, sym, map(i -> (1, -1)[i], k)))
end

"""
    CavityProblem(grid, design, source, ω; symmetry_reduction=true, kwargs...)

Convenience constructor using [`ScalarHelmholtz`](@ref) with the PML evaluated at `ω`.
If the design region has symmetries and the background permittivity and the source are
invariant under them, the problem is solved on the symmetric fields only
([`SymmetryReduced`](@ref)). That is exact for the LDOS of the source and its resonances, and
it makes every solve several times cheaper. Set `symmetry_reduction=false` to solve on the
full grid (same results up to round-off).
"""
CavityProblem(g::Grid, design::DesignRegion, b, ω::Real; kw...) =
    CavityProblem(ScalarHelmholtz(g; ω_pml = ω), design, b, ω; kw...)

# The widest linewidth a mode of the design region can have: Γ_t = 1/(n D), the inverse time light
# takes to cross it (n = √Re ε_max, D the region's largest extent; c = 1). A cavity mode lives
# longer than one transit, 2/Γ > n D, i.e. Γ < Γ_t, or Q > ω n D / 2. Anything broader is the
# background's response to the source (or, with no dominant mode, an artifact of the one-pole
# fit, which can then even land in the upper half plane).
function _transit_width(d::DesignRegion)
    cart = CartesianIndices(size(d.grid))[d.indices]
    D = maximum(
        (maximum(I[a] for I in cart) - minimum(I[a] for I in cart) + 1) * d.grid.h[a] for a in eachindex(d.grid.h)
    )
    1 / (sqrt(real(d.ε_max)) * D)
end
