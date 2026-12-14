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
_project(::NoProjection, x̃, gx, gy) = x̃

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
_project(P::TanhProjection, x̃, gx, gy) = threshold(x̃, P.β, P.η)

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

# Per-pixel smoothed projection. `R` (the pixel radius) is folded in at construction of
# the design region; here it is passed through the struct via a closure.
function _subpixel(x̃, gx, gy, β, η, R)
    helper = gx^2 + gy^2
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
                 projection=NoProjection())

Maps design variables `p ∈ [0,1]^count(mask)` to the full permittivity vector:

1. `ρ̃ = W p` — normalized conic filter of radius `filter_radius` restricted to the mask
   (no wrap-around; `filter_radius=0` disables it),
2. `ρ̂ = P(ρ̃)` — projection (see [`TanhProjection`](@ref), [`SubpixelProjection`](@ref)),
3. `ε = ε_min + (ε_max − ε_min) ρ̂` on the mask, `ε_background` elsewhere.

`ε_max`/`ε_min` may be complex to model material loss. `ε_background` may be a scalar or an
array of `size(grid)` (e.g. to embed fixed structures).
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
    Gx::SparseMatrixCSC{Float64, Int}
    Gy::SparseMatrixCSC{Float64, Int}
    pixel_radius::Float64
end

function DesignRegion(
    g::Grid{N},
    mask::AbstractArray{Bool};
    ε_background = 1,
    ε_min = 1,
    ε_max = 12,
    filter_radius::Real = 0,
    projection::AbstractProjection = NoProjection(),
) where {N}
    size(mask) == size(g) || throw(DimensionMismatch("mask size $(size(mask)) ≠ grid size $(size(g))"))
    any(mask) || throw(ArgumentError("design mask is empty"))
    mask = BitArray(mask)
    idx = findall(vec(mask))
    εbg = ε_background isa Number ? fill(ComplexF64(ε_background), length(g)) : ComplexF64.(vec(ε_background))
    length(εbg) == length(g) || throw(DimensionMismatch("ε_background has wrong length"))
    W = filter_radius > 0 ? conic_filter_matrix(g, mask, filter_radius) : sparse(1.0I, length(idx), length(idx))
    Gx, Gy = uses_spatial_gradient(projection) ? gradient_matrices(g, mask) : (spzeros(0, 0), spzeros(0, 0))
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
        Gx,
        Gy,
        R,
    )
end

Base.length(d::DesignRegion) = length(d.indices)

"""
    with_projection(design, projection)

Copy of `design` with a different projection (e.g. for β-continuation). The filter is reused.
"""
function with_projection(d::DesignRegion{N}, P::AbstractProjection) where {N}
    Gx, Gy = uses_spatial_gradient(P) && size(d.Gx, 1) == 0 ? gradient_matrices(d.grid, d.mask) : (d.Gx, d.Gy)
    R = P isa SubpixelProjection ? P.radius_factor * minimum(d.grid.h) : 0.0
    DesignRegion{N, typeof(P)}(d.grid, d.mask, d.indices, d.ε_background, d.ε_min, d.ε_max, d.W, P, Gx, Gy, R)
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
    gradient_matrices(grid, mask) -> (Gx, Gy)

Finite-difference spatial-gradient operators on the design nodes: central differences
where both neighbors are in the mask, one-sided otherwise, zero for isolated nodes.
`Gy` is empty in 1D.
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
    Gx = build(1)
    Gy = N >= 2 ? build(2) : spzeros(n, n)
    Gx, Gy
end

# --------------------------------------------------------------------------------------
# forward / backward

_pixel_fun(d::DesignRegion{N, SubpixelProjection}) where {N} =
    (x, gx, gy) -> _subpixel(x, gx, gy, d.projection.β, d.projection.η, d.pixel_radius)
_pixel_fun(d::DesignRegion) = (x, gx, gy) -> _project(d.projection, x, gx, gy)

"""
    filtered_density(design, p) -> ρ̃
    projected_density(design, p) -> ρ̂
"""
filtered_density(d::DesignRegion, p) = d.W * p

function projected_density(d::DesignRegion, p)
    x̃ = filtered_density(d, p)
    d.projection isa NoProjection && return x̃
    f = _pixel_fun(d)
    if uses_spatial_gradient(d.projection)
        gx, gy = d.Gx * x̃, d.Gy * x̃
        return f.(x̃, gx, gy)
    end
    f.(x̃, 0.0, 0.0)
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
            gx, gy = d.Gx * x̃, d.Gy * x̃
            J = [ForwardDiff.gradient(v -> f(v[1], v[2], v[3]), SVector(x̃[i], gx[i], gy[i])) for i in eachindex(x̃)]
            getindex.(J, 1) .* gρ̂ .+ d.Gx' * (getindex.(J, 2) .* gρ̂) .+ d.Gy' * (getindex.(J, 3) .* gρ̂)
        else
            ForwardDiff.derivative.(x -> f(x, 0.0, 0.0), x̃) .* gρ̂
        end
    end
    d.W' * gx̃
end

"""
    density_from_permittivity(design, ε) -> p

Inverse of the interpolation step (ignores filter/projection): the natural design variables
for a given permittivity, clamped to [0, 1]. Useful to start from a hand-made structure.
"""
function density_from_permittivity(d::DesignRegion, ε)
    clamp.(real.((vec(ε)[d.indices] .- d.ε_min) ./ (d.ε_max - d.ε_min)), 0, 1)
end
