# Design parameterization:  p ∈ [0,1]^n  ──filter──▶ ρ̃ ──projection──▶ ρ̂ ──interp──▶ ε
#
# p lives only on the design-region nodes (a mask); everything outside keeps its
# background permittivity. Each stage has an explicit forward map and vector-Jacobian
# product, so no automatic differentiation is needed for the (linear) filter and
# ForwardDiff is used only for the per-pixel scalar projection functions.

abstract type AbstractProjection end

"""
    NoProjection()

Identity projection: ρ̂ = ρ̃.
"""
struct NoProjection <: AbstractProjection end
_project(::NoProjection, x̃, h2) = x̃

"""
    TanhProjection(β, η=0.5)

Smoothed Heaviside threshold `ρ̂ = [tanh(βη) + tanh(β(ρ̃−η))] / [tanh(βη) + tanh(β(1−η))]`.
`β = Inf` gives a hard step (zero gradient almost everywhere; use [`SubpixelProjection`](@ref)
instead if you need β = ∞).
"""
struct TanhProjection <: AbstractProjection
    β::Float64
    η::Float64
end
TanhProjection(β; η = 0.5) = TanhProjection(β, η)
_project(P::TanhProjection, x̃, h2) = threshold(x̃, P.β, P.η)

"""
    threshold(x, β, η)

Scalar smoothed Heaviside used by the projections.
"""
function threshold(x, β, η)
    isinf(β) && return x > η ? one(x) : zero(x)
    (tanh(β * η) + tanh(β * (x - η))) / (tanh(β * η) + tanh(β * (1 - η)))
end

"""
    SubpixelProjection(β, η=0.5; radius_factor=0.55)

Projection with sub-pixel smoothing of the material interface (after Hammond et al.):
pixels whose filtered density crosses η within `radius_factor × h` of their center get a
fill-factor-weighted average of the projected values on either side. This keeps the
gradient nonzero even for β = ∞, so binary designs can still be refined.
"""
struct SubpixelProjection <: AbstractProjection
    β::Float64
    η::Float64
    radius_factor::Float64
end
SubpixelProjection(β; η = 0.5, radius_factor = 0.55) = SubpixelProjection(β, η, radius_factor)

# Per-pixel smoothed projection. `h2 = |∇ρ̃|²` (any dimension). `R` (the pixel radius) is
# folded in at construction of the design region; here it is passed through a closure.
function _subpixel(x̃, h2, β, η, R)
    helper = h2
    nonzero = helper > 0
    gnorm = sqrt(nonzero ? helper : one(helper))
    d = (η - x̃) / gnorm
    needs = nonzero && abs(d) <= R
    xproj = threshold(x̃, β, η)
    needs || return xproj + zero(gnorm)        # promote type for ForwardDiff
    r = d / R
    fill = 0.5 - 15 / 16 * r + 5 / 8 * r^3 - 3 / 16 * r^5
    x_minus = x̃ - gnorm * R
    x_plus = x̃ + gnorm * R
    x_minus_eff = d > 0 ? (x̃ * d + x_minus * (R - d)) / R : x_minus
    x_plus_eff = d > 0 ? x_plus : (-x̃ * d + x_plus * (R + d)) / R
    (1 - fill) * threshold(x_minus_eff, β, η) + fill * threshold(x_plus_eff, β, η)
end

uses_spatial_gradient(::AbstractProjection) = false
uses_spatial_gradient(::SubpixelProjection) = true

"""
    DesignRegion(grid, mask; ε_background=1, ε_min=1, ε_max=12, filter_radius=0,
                 projection=NoProjection(), symmetry=(), fixed_solid=nothing, fixed_void=nothing)

Maps design variables `p ∈ [0,1]^length(design)` to the full permittivity vector:

0. `x = S p` — copy each variable onto its symmetry orbit (see [`symmetry_map`](@ref);
   `symmetry` is e.g. `(:mirror_x, :mirror_y)` or `:c4`),
1. `ρ̃ = W x` — normalized conic filter of radius `filter_radius` restricted to the mask
   (no wrap-around; `filter_radius=0` disables it),
2. `ρ̂ = P(ρ̃)` — projection (see [`TanhProjection`](@ref), [`SubpixelProjection`](@ref)),
3. `ε = ε_min + (ε_max − ε_min) ρ̂` on the mask, `ε_background` elsewhere.

`ε_max`/`ε_min` may be complex to model material loss. `ε_background` may be a scalar or an
array of `size(grid)` (e.g. to embed fixed structures). `fixed_solid` / `fixed_void` are
boolean arrays of `size(grid)`: those nodes are removed from the design and pinned to
`ε_max` / `ε_min` (e.g. a fixed core or a guaranteed air gap around the source).
"""
struct DesignRegion{N, P <: AbstractProjection}
    grid::Grid{N}
    mask::BitArray{N}
    indices::Vector{Int}
    ε_background::Vector{ComplexF64}
    ε_min::ComplexF64
    ε_max::ComplexF64
    W::SparseMatrixCSC{Float64, Int}
    projection::P
    G::Vector{SparseMatrixCSC{Float64, Int}}     # spatial-gradient operators, one per axis (subpixel only)
    pixel_radius::Float64
    S::SparseMatrixCSC{Float64, Int}
    symmetry::Tuple{Vararg{Symbol}}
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
    symmetry = symmetry isa Symbol ? (symmetry,) : Tuple(Symbol.(symmetry))
    S = symmetry_map(g, mask, symmetry)
    W = filter_radius > 0 ? conic_filter_matrix(g, mask, filter_radius) : sparse(1.0I, length(idx), length(idx))
    G = uses_spatial_gradient(projection) ? collect(gradient_matrices(g, mask)) : SparseMatrixCSC{Float64, Int}[]
    R = projection isa SubpixelProjection ? projection.radius_factor * minimum(g.h) : 0.0
    DesignRegion{N, typeof(projection)}(
        g,
        mask,
        idx,
        εbg,
        ComplexF64(ε_min),
        ComplexF64(ε_max),
        W,
        projection,
        G,
        R,
        S,
        symmetry,
    )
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
    R = P isa SubpixelProjection ? P.radius_factor * minimum(d.grid.h) : 0.0
    DesignRegion{N, typeof(P)}(
        d.grid,
        d.mask,
        d.indices,
        d.ε_background,
        d.ε_min,
        d.ε_max,
        d.W,
        P,
        G,
        R,
        d.S,
        d.symmetry,
    )
end

const SYMMETRIES = (:mirror, :mirror_x, :mirror_y, :mirror_z, :c2, :c4)

# Image of a Cartesian index under a symmetry generator. Mirrors act about the grid
# center (node i ↔ n+1−i), which is where `center(grid)` places masks by default.
function _image(sym::Symbol, I::CartesianIndex{N}, n::NTuple{N, Int}) where {N}
    if sym === :mirror || sym === :mirror_x
        return CartesianIndex(ntuple(d -> d == 1 ? n[1] + 1 - I[1] : I[d], N))
    elseif sym === :mirror_y
        return CartesianIndex(ntuple(d -> d == 2 ? n[2] + 1 - I[2] : I[d], N))
    elseif sym === :mirror_z
        return CartesianIndex(ntuple(d -> d == 3 ? n[3] + 1 - I[3] : I[d], N))
    elseif sym === :c2
        return CartesianIndex(ntuple(d -> n[d] + 1 - I[d], N))
    else # :c4, rotation by 90° about the center (about the z axis in 3D)
        return CartesianIndex(ntuple(d -> d == 1 ? n[1] + 1 - I[2] : d == 2 ? I[1] : I[d], N))
    end
end

function _find_root!(parent, i)
    while parent[i] != i
        parent[i] = parent[parent[i]]
        i = parent[i]
    end
    i
end

"""
    symmetry_map(grid, mask, symmetries) -> SparseMatrixCSC

0/1 matrix `S` (design nodes × orbits) that expands reduced design variables to all nodes
of `mask`, so that `S * p` is invariant under the group generated by `symmetries`:

- `:mirror` (1D) / `:mirror_x` — reflection x ↦ −x about the grid center,
- `:mirror_y` — reflection y ↦ −y,
- `:mirror_z` — reflection z ↦ −z (3D),
- `:c2` — inversion through the center (rotation by 180° in 2D),
- `:c4` — rotation by 90° about the z axis (needs equal x and y node counts and spacings).

Symmetries are about the grid [`center`](@ref). The mask itself must be invariant,
otherwise an `ArgumentError` is thrown. With no symmetries `S` is the identity.
"""
function symmetry_map(g::Grid{N}, mask::AbstractArray{Bool}, symmetries) where {N}
    idx = findall(vec(mask))
    nd = length(idx)
    isempty(symmetries) && return sparse(1.0I, nd, nd)
    for s in symmetries
        s in SYMMETRIES || throw(ArgumentError("unknown symmetry :$s; expected one of $SYMMETRIES"))
        N == 1 && s ∉ (:mirror, :mirror_x, :c2) && throw(ArgumentError("symmetry :$s needs a 2D grid"))
        N < 3 && s === :mirror_z && throw(ArgumentError("symmetry :mirror_z needs a 3D grid"))
        if s === :c4 && (g.n[1] != g.n[2] || !isapprox(g.h[1], g.h[2]))
            throw(ArgumentError(":c4 symmetry needs a square grid with equal spacings"))
        end
    end
    cart = CartesianIndices(size(g))
    lin = LinearIndices(size(g))
    pos = zeros(Int, length(g))
    pos[idx] .= 1:nd
    parent = collect(1:nd)
    for (i, gi) in enumerate(idx), s in symmetries
        J = _image(s, cart[gi], size(g))
        j = pos[lin[J]]
        j == 0 && throw(ArgumentError("design mask is not invariant under :$s (node $(Tuple(cart[gi])) ↦ $(Tuple(J)))"))
        ri, rj = _find_root!(parent, i), _find_root!(parent, j)
        ri != rj && (parent[max(ri, rj)] = min(ri, rj))
    end
    roots = [_find_root!(parent, i) for i in 1:nd]
    orbit = zeros(Int, nd)
    norb = 0
    for i in 1:nd
        if roots[i] == i
            norb += 1
            orbit[i] = norb
        end
    end
    sparse(1:nd, [orbit[r] for r in roots], ones(nd), nd, norb)
end

"""
    conic_filter_matrix(grid, mask, radius) -> SparseMatrixCSC

Row-normalized conic ("hat") filter `w(r) = max(0, 1 − r/radius)` coupling design nodes
within `radius` of each other. Rows are normalized over in-mask neighbors only, so the
filter neither wraps around nor leaks into fixed regions.
"""
function conic_filter_matrix(g::Grid{N}, mask::AbstractArray{Bool}, radius::Real) where {N}
    cart = CartesianIndices(size(g))
    lin = LinearIndices(size(g))
    pos = zeros(Int, length(g))                 # grid linear index -> design index
    idx = findall(vec(mask))
    pos[idx] .= 1:length(idx)
    reach = ntuple(d -> floor(Int, radius / g.h[d]), N)
    offsets = CartesianIndices(ntuple(d -> (-reach[d]):reach[d], N))
    rows, cols, vals = Int[], Int[], Float64[]
    for (i, gi) in enumerate(idx)
        I = cart[gi]
        for o in offsets
            J = I + o
            checkbounds(Bool, cart, J) || continue
            j = pos[lin[J]]
            j == 0 && continue
            r = sqrt(sum(abs2(o[d] * g.h[d]) for d in 1:N))
            w = 1 - r / radius
            w > 0 || continue
            push!(rows, i)
            push!(cols, j)
            push!(vals, w)
        end
    end
    W = sparse(rows, cols, vals, length(idx), length(idx))
    s = vec(sum(W; dims = 2))
    Diagonal(1 ./ s) * W
end

"""
    gradient_matrices(grid, mask) -> (G₁, …, G_N)

Finite-difference spatial-gradient operators on the design nodes: central differences
where both neighbors are in the mask, one-sided otherwise, zero for isolated nodes.
One operator per axis (`(Gx,)` in 1D, `(Gx, Gy)` in 2D, `(Gx, Gy, Gz)` in 3D).
"""
function gradient_matrices(g::Grid{N}, mask::AbstractArray{Bool}) where {N}
    cart = CartesianIndices(size(g))
    lin = LinearIndices(size(g))
    pos = zeros(Int, length(g))
    idx = findall(vec(mask))
    pos[idx] .= 1:length(idx)
    n = length(idx)
    function build(axis)
        rows, cols, vals = Int[], Int[], Float64[]
        e = CartesianIndex(ntuple(d -> d == axis ? 1 : 0, N))
        h = g.h[axis]
        for (i, gi) in enumerate(idx)
            I = cart[gi]
            jp = checkbounds(Bool, cart, I + e) ? pos[lin[I + e]] : 0
            jm = checkbounds(Bool, cart, I - e) ? pos[lin[I - e]] : 0
            if jp > 0 && jm > 0
                append!(rows, (i, i))
                append!(cols, (jp, jm))
                append!(vals, (1 / 2h, -1 / 2h))
            elseif jp > 0
                append!(rows, (i, i))
                append!(cols, (jp, i))
                append!(vals, (1 / h, -1 / h))
            elseif jm > 0
                append!(rows, (i, i))
                append!(cols, (i, jm))
                append!(vals, (1 / h, -1 / h))
            end
        end
        sparse(rows, cols, vals, n, n)
    end
    ntuple(build, N)
end

# --------------------------------------------------------------------------------------
# forward / backward

_pixel_fun(d::DesignRegion{N, SubpixelProjection}) where {N} =
    (x, h2) -> _subpixel(x, h2, d.projection.β, d.projection.η, d.pixel_radius)
_pixel_fun(d::DesignRegion) = (x, h2) -> _project(d.projection, x, h2)

_gradient_norm2(d::DesignRegion, x̃) = sum(abs2.(G * x̃) for G in d.G)

"""
    filtered_density(design, p) -> ρ̃
    projected_density(design, p) -> ρ̂
"""
filtered_density(d::DesignRegion, p) = d.W * (d.S * p)

function projected_density(d::DesignRegion, p)
    x̃ = filtered_density(d, p)
    d.projection isa NoProjection && return x̃
    f = _pixel_fun(d)
    if uses_spatial_gradient(d.projection)
        return f.(x̃, _gradient_norm2(d, x̃))
    end
    f.(x̃, 0.0)
end

"""
    permittivity(design, p) -> Vector{ComplexF64}

Full permittivity vector (length `length(grid)`) for design variables `p`.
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
    gρ̂ = real.(gε[d.indices] .* (d.ε_max - d.ε_min))
    gx̃ = if d.projection isa NoProjection
        gρ̂
    else
        x̃ = filtered_density(d, p)
        f = _pixel_fun(d)
        if uses_spatial_gradient(d.projection)
            h2 = _gradient_norm2(d, x̃)
            J = [ForwardDiff.gradient(v -> f(v[1], v[2]), SVector(x̃[i], h2[i])) for i in eachindex(x̃)]
            w = 2 .* getindex.(J, 2) .* gρ̂            # ∂ρ̂/∂|∇ρ̃|² · 2∇ρ̃ per axis
            getindex.(J, 1) .* gρ̂ .+ sum(G' * (w .* (G * x̃)) for G in d.G)
        else
            ForwardDiff.derivative.(x -> f(x, 0.0), x̃) .* gρ̂
        end
    end
    d.S' * (d.W' * gx̃)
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

"""
    transfer_design(from::DesignRegion, to::DesignRegion, p) -> p′

Design variables for `to` that reproduce the design `p` of `from` on another grid (e.g. a
finer resolution). The raw design field `x = S p` is interpolated multilinearly to the nodes
of `to`'s design region, using only nodes inside `from`'s region (weights renormalized), and
then averaged over `to`'s symmetry orbits: `p′ = (SᵀS)⁻¹ Sᵀ x′`. Both regions must lie in
the same physical frame (same PML width); the filter radius is physical, so the filtered
design is resolution-independent.
"""
function transfer_design(from::DesignRegion{N}, to::DesignRegion{N}, p::AbstractVector) where {N}
    gf, gt = from.grid, to.grid
    gf.dpml ≈ gt.dpml || throw(ArgumentError("the grids must have the same PML width"))
    x = zeros(gf.n)
    inside = falses(gf.n)
    x[from.indices] .= from.S * p
    inside[from.indices] .= true
    corners = CartesianIndices(ntuple(_ -> 0:1, N))
    xt = similar(to.indices, Float64)
    for (k, lin) in enumerate(to.indices)
        I = CartesianIndices(gt.n)[lin]
        # fractional coarse index of this node: coordinate = i·h − dpml
        f = ntuple(d -> (I[d] * gt.h[d]) / gf.h[d], N)
        i0 = ntuple(d -> clamp(floor(Int, f[d]), 1, gf.n[d] - 1), N)
        t = ntuple(d -> clamp(f[d] - i0[d], 0.0, 1.0), N)
        num = den = 0.0
        for c in corners
            J = CartesianIndex(ntuple(d -> i0[d] + c[d], N))
            inside[J] || continue
            w = prod(ntuple(d -> c[d] == 1 ? t[d] : 1 - t[d], N))
            num += w * x[J]
            den += w
        end
        xt[k] = den > 0 ? num / den : _nearest_inside(x, inside, f)
    end
    clamp.((to.S' * xt) ./ vec(sum(to.S; dims = 1)), 0, 1)
end

# value at the region node nearest to the fractional index f (for a node with no region
# neighbours, e.g. a finer grid's region reaching past the coarse region's edge)
function _nearest_inside(x, inside, f)
    best, d2 = 0.5, Inf
    for J in findall(inside)
        e = sum(abs2, Tuple(J) .- f)
        e < d2 && ((best, d2) = (x[J], e))
    end
    best
end
