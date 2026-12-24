# Design parameterization:  p ∈ [0,1]^n  ──filter──▶ ρ̃ ──projection──▶ ρ̂ ──interp──▶ ε
#
# p lives only on the design-region nodes (a mask); everything outside keeps its
# background permittivity. Each stage has an explicit forward map and vector-Jacobian
# product, written by hand.

# The map: x = S p copies each variable onto its symmetry orbit (`symmetry_map`); ρ̃ = W x is the normalized filter
# restricted to the mask, with no wrap-around; ρ̂ = P(ρ̃); ε = ε_min + (ε_max − ε_min) ρ̂ on the mask.
# Nodes in fixed_solid and fixed_void are removed from the design.
"""
    DesignRegion(grid, mask; ε_background=1, ε_min=1, ε_max=12, filter_radius=0,
                 projection=NoProjection(), symmetry=(),
                 fixed_solid=nothing, fixed_void=nothing)

The part of the grid that may change, and the map from the design variables `p`, each between 0 and 1, to the
permittivity: symmetry, then filter, then projection, then linear interpolation from `ε_min` to `ε_max`.
`length(design)` is the number of design variables.

- `mask`: the design nodes, for example from `box_mask`.
- `ε_background`: permittivity outside the design, a number or an array of `size(grid)`.
- `ε_min`, `ε_max`: the two materials. A positive imaginary part is material loss.
- `filter_radius`: radius of the conic filter, which sets the length scale; 0 turns the filter off.
- `projection`: for example a [`TanhProjection`](@ref).
- `symmetry`: one or several of `:mirror_x`, `:mirror_y`, `:mirror_z` (`:mirror` in 1D), the rotations `:c2`, `:c3`, `:c4`, …, or
  orthogonal matrices, about the center of the grid. A square grid allows the rotations 2 and 4, a [`PolarGrid`](@ref) every N that
  divides its number of angles.
- `fixed_solid`, `fixed_void`: masks of nodes held at `ε_max` or `ε_min`.
"""
struct DesignRegion{N, P <: AbstractProjection}
    grid::Grid{N}
    mask::BitArray{N}
    indices::Vector{Int}
    ε_background::Vector{ComplexF64}
    ε_min::ComplexF64
    ε_max::ComplexF64
    projection::P
    G::Vector{SparseMatrixCSC{Float64, Int}}     # spatial gradient, one per axis (subpixel only)
    pixel_radius::Vector{Float64}                # half the width over which a pixel sees a surface, on the design nodes
    S::SparseMatrixCSC{Float64, Int}
    F::SparseMatrixCSC{Float64, Int}             # the filter, from and to one value per orbit
    G_orbits::Vector{SparseMatrixCSC{Float64, Int}}      # and the gradient
    symmetry::Tuple
    points::Base.RefValue{Any}                   # `_design_points`, formed on first use
    projected::Base.RefValue{Any}                # `_projected` and `_surface` of the last p
    surface::Base.RefValue{Any}
end

# f(), or what it gave at the last call if `p` and `key` have not changed since. One evaluation of an objective needs the
# same design for its material and for each gradient. Callers must not write to the result.
function _remembered(f, cell, p, key = nothing)
    last = cell[]
    last !== nothing && last[1] == p && last[2] === key && return last[3]
    result = f()
    cell[] = (collect(Float64, p), key, result)
    result
end

function DesignRegion(
    g::Grid{N},
    mask::AbstractArray{Bool};
    ε_background = 1,
    ε_min = 1,
    ε_max = 12,
    filter_radius::Real = 0,
    projection::AbstractProjection = NoProjection(),
    symmetry = (),
    fixed_solid = nothing,
    fixed_void = nothing,
) where {N}
    size(mask) == size(g) || throw(DimensionMismatch("mask size $(size(mask)) ≠ grid size $(size(g))"))
    mask = BitArray(mask)
    εbg = ε_background isa Number ? fill(ComplexF64(ε_background), length(g)) : ComplexF64.(vec(ε_background))
    length(εbg) == length(g) || throw(DimensionMismatch("ε_background has wrong length"))
    for (fixed, value) in ((fixed_solid, ε_max), (fixed_void, ε_min))
        fixed === nothing && continue
        size(fixed) == size(g) || throw(DimensionMismatch("fixed mask size $(size(fixed)) ≠ grid size $(size(g))"))
        εbg[vec(fixed)] .= value
        mask .&= .!fixed
    end
    any(mask) || throw(ArgumentError("design mask is empty"))
    idx = findall(vec(mask))
    _even(g) ||
        all(I -> all(a -> _cell_width(g, a, I[a]) ≈ g.h[a], 1:N), findall(mask)) ||
        throw(ArgumentError("the design must lie inside the grid's fine_box"))
    symmetry = symmetry isa Union{Symbol, AbstractMatrix} ? (symmetry,) : Tuple(symmetry)
    S = symmetry_map(g, mask, symmetry)
    # Only one row per orbit is formed: the full filter of a polar grid takes gigabytes
    F =
        filter_radius > 0 ? conic_filter_matrix(g, mask, filter_radius, _orbit_nodes(S)) * S :
        sparse(1.0I, size(S, 2), size(S, 2))
    G = uses_spatial_gradient(projection) ? collect(gradient_matrices(g, mask)) : SparseMatrixCSC{Float64, Int}[]
    R = _pixel_radius(g, idx, projection)
    DesignRegion{N, typeof(projection)}(
        g,
        mask,
        idx,
        εbg,
        ComplexF64(ε_min),
        ComplexF64(ε_max),
        projection,
        G,
        R,
        S,
        F,
        _on_orbits.(G, Ref(S)),
        symmetry,
        Ref{Any}(nothing),
        Ref{Any}(nothing),
        Ref{Any}(nothing),
    )
end

# On a polar grid the longer side of the pixel, so that no surface slips between two pixels
_pixel_radius(g::Grid, nodes, P) = zeros(length(nodes))
function _pixel_radius(g::Grid{N}, nodes, P::SubpixelProjection) where {N}
    _cartesian(g) && return fill(P.radius_factor * minimum(g.h), length(nodes))
    [P.radius_factor * maximum(g.h .* g.scales(q)[1:N]) for q in Iterators.product(coordinates(g)...)][nodes]
end

"""
    length(design)

Number of free design variables: one per symmetry orbit of the design nodes (equal to
`count(design.mask)` without symmetry).
"""
Base.length(d::DesignRegion) = size(d.S, 2)

"""
    with_projection(design, projection)

Copy of `design` with a different projection (e.g. for β-continuation). The filter is reused.
"""
function with_projection(d::DesignRegion{N}, P::AbstractProjection) where {N}
    G = uses_spatial_gradient(P) && isempty(d.G) ? collect(gradient_matrices(d.grid, d.mask)) : d.G
    G_orbits = length(G) == length(d.G_orbits) ? d.G_orbits : _on_orbits.(G, Ref(d.S))
    R = _pixel_radius(d.grid, d.indices, P)
    DesignRegion{N, typeof(P)}(
        d.grid,
        d.mask,
        d.indices,
        d.ε_background,
        d.ε_min,
        d.ε_max,
        P,
        G,
        R,
        d.S,
        d.F,
        G_orbits,
        d.symmetry,
        d.points,
        Ref{Any}(nothing),
        Ref{Any}(nothing),
    )
end

# --------------------------------------------------------------------------------------
# forward / backward

# Pixels of one symmetry orbit share one density, so the filter and the projection work on one pixel per orbit (an eighth
# of them with three mirrors) and `S` copies the result to the others. For an operator `A` on the design nodes that
# commutes with the symmetry, this is `A` from orbit values to orbit values.
_on_orbits(A, S) = _one_per_orbit(A, S) * S
_orbit_nodes(S) = rowvals(S)[S.colptr[1:(end - 1)]]
_one_per_orbit(A, S) = A[_orbit_nodes(S), axes(A)[2:end]...]
# The gradient's components are not symmetric, but |∇ρ̃|² is, and nothing else of them is used here.
_gradient_norm2(d::DesignRegion, x̃) =
    uses_spatial_gradient(d.projection) ? sum(abs2.(G * x̃) for G in d.G_orbits) : zero(x̃)
# (ρ̂, ∂ρ̂/∂ρ̃, ∂ρ̂/∂|∇ρ̃|²) of every orbit, from its filtered density
_project_all(d::DesignRegion, x̃) =
    _project.(Ref(d.projection), x̃, _gradient_norm2(d, x̃), _one_per_orbit(d.pixel_radius, d.S))
# ρ̃ and `_project_all` at p
_projected(d::DesignRegion, p) = _remembered(d.projected, p) do
    x̃ = d.F * p
    x̃, _project_all(d, x̃)
end::Tuple{Vector{Float64}, Vector{NTuple{3, Float64}}}

"""
    filtered_density(design, p) -> ρ̃
    projected_density(design, p) -> ρ̂

One value per design node.
"""
filtered_density(d::DesignRegion, p) = d.S * first(_projected(d, p))

projected_density(d::DesignRegion, p) = d.S * first.(last(_projected(d, p)))

"""
    permittivity(design, p) -> Vector{ComplexF64}

Permittivity at every node of the grid for the design variables `p`. `reshape(ε, size(grid))` gives the array.
"""
function permittivity(d::DesignRegion, p)
    length(p) == length(d) || throw(DimensionMismatch("expected $(length(d)) design variables, got $(length(p))"))
    ε = copy(d.ε_background)
    ε[d.indices] .= d.ε_min .+ (d.ε_max - d.ε_min) .* projected_density(d, p)
    ε
end

"""
    design_vjp(design, p, gε) -> Vector{Float64}

Pull back a permittivity gradient through the design map. `gε` is the complex vector with
`δf = Re(Σ gε .* δε)` (see the objective functions); returns `∂f/∂p`.
"""
function design_vjp(d::DesignRegion, p, gε)
    gρ̂ = d.S' * real.(gε[d.indices] .* (d.ε_max - d.ε_min))
    x̃, J = _projected(d, p)
    gx̃ = getindex.(J, 2) .* gρ̂
    if uses_spatial_gradient(d.projection)
        w = 2 .* getindex.(J, 3) .* gρ̂            # ∂ρ̂/∂|∇ρ̃|² · 2∇ρ̃ per axis
        gx̃ = gx̃ .+ sum(G' * (w .* (G * x̃)) for G in d.G_orbits)
    end
    d.F' * gx̃
end

"""
    density_from_permittivity(design, ε) -> p

Inverse of the interpolation step (ignores filter/projection): the natural design variables
for a given permittivity, clamped to [0, 1] and averaged over symmetry orbits. Useful to
start from a hand-made structure.
"""
function density_from_permittivity(d::DesignRegion, ε)
    x = clamp.(real.((vec(ε)[d.indices] .- d.ε_min) ./ (d.ε_max - d.ε_min)), 0, 1)
    (d.S' * x) ./ vec(sum(d.S; dims = 1))
end
