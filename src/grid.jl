# Cartesian finite-difference grids with a PML on every side.
#
# Layout: the computational box [0, L + 2dpml] along each axis has homogeneous
# Dirichlet walls at both ends and `n` interior nodes, n = round((L + 2dpml) * resolution),
# spacing h = (L + 2dpml) / (n + 1). Coordinates are reported shifted by -dpml, so the
# physical (non-PML) region is roughly [0, L]. This matches the discretization of the
# paper-v1 code exactly, so results stay comparable.
#
# Multi-dimensional fields are stored as plain Julia arrays of size `size(grid)`
# (x fastest), and flattened with `vec` for the sparse linear algebra.

"""
    Grid(L; resolution=20, dpml=0.5, Rpml=1e-8)
    Grid((Lx, Ly); resolution=20, dpml=0.5, Rpml=1e-8)

Uniform Cartesian grid of physical size `L` (1D) or `(Lx, Ly)` (2D) surrounded by a
perfectly matched layer of thickness `dpml` on every side. `Rpml` is the target
round-trip *power* reflection of the PML at normal incidence (in the continuum limit).
Lengths are in units of the vacuum wavelength at ω = 2π. `Rpml = 1e-8` is measured to
reflect less than a steeper 1e-20 at every resolution (finite differences reflect the
steeper grading); amplitude reflection at `dpml = 0.5`: 1.5e-3 at resolution 10, 4e-5 at
20. A thinner `dpml = 0.3` reflects more (7e-4 at 20) but gave the LDOS and Q of an
optimized 2D cavity (Q 7×10⁴, resolution 30) to 0.05%, with 15% fewer nodes (about 35% in
3D): a fair choice for large runs at resolution ≥ 20.
"""
struct Grid{N}
    L::NTuple{N, Float64}         # physical size (without PML)
    dpml::Float64
    Rpml::Float64
    resolution::Float64
    n::NTuple{N, Int}             # interior nodes per axis
    h::NTuple{N, Float64}         # spacing per axis
end

function Grid(L::NTuple{N, Real}; resolution::Real = 20, dpml::Real = 0.5, Rpml::Real = 1e-8) where {N}
    resolution > 0 || throw(ArgumentError("resolution must be positive"))
    dpml > 0 || throw(ArgumentError("dpml must be positive"))
    0 < Rpml < 1 || throw(ArgumentError("Rpml must lie in (0, 1)"))
    all(>(0), L) || throw(ArgumentError("lengths must be positive"))
    n = ntuple(i -> round(Int, (L[i] + 2dpml) * resolution), N)
    h = ntuple(i -> (L[i] + 2dpml) / (n[i] + 1), N)
    Grid{N}(Float64.(L), Float64(dpml), Float64(Rpml), Float64(resolution), n, h)
end
Grid(L::Real; kw...) = Grid((L,); kw...)

Base.ndims(::Grid{N}) where {N} = N
Base.size(g::Grid) = g.n
Base.length(g::Grid) = prod(g.n)

"""
    coordinates(grid) -> NTuple of coordinate vectors

Node coordinates along each axis, shifted so that the PML/physical interface sits near 0.
"""
coordinates(g::Grid{N}) where {N} = ntuple(i -> (1:g.n[i]) .* g.h[i] .- g.dpml, N)

"""
    pml_distance(grid) -> Array

Distance from each node to the PML: the physical region is `[0, L]` along each axis in
[`coordinates`](@ref), so a node inside the PML has a negative distance.
"""
function pml_distance(g::Grid{N}) where {N}
    xs = coordinates(g)
    [minimum(min(xs[a][I[a]], g.L[a] - xs[a][I[a]]) for a in 1:N) for I in CartesianIndices(size(g))]
end

"""
    cell_volume(grid)

Volume (length, area) element of one node.
"""
cell_volume(g::Grid) = prod(g.h)

"""
    center(grid)

Geometric center of the node cloud (the mean coordinate along each axis).
"""
center(g::Grid{N}) where {N} = ntuple(i -> (g.n[i] + 1) * g.h[i] / 2 - g.dpml, N)

"""
    nearest_index(grid, point) -> CartesianIndex

Index of the node closest to `point` (a number in 1D or a tuple).
"""
function nearest_index(g::Grid{N}, p) where {N}
    p = p isa Number ? (p,) : Tuple(p)
    length(p) == N || throw(DimensionMismatch("point has $(length(p)) coordinates, grid has $N"))
    CartesianIndex(ntuple(i -> clamp(round(Int, (p[i] + g.dpml) / g.h[i]), 1, g.n[i]), N))
end

# --------------------------------------------------------------------------------------
# Masks

"""
    box_mask(grid, size; center=center(grid)) -> BitArray

Nodes strictly inside an axis-aligned box of the given `size` (number or tuple).
"""
function box_mask(g::Grid{N}, sz; center = center(g)) where {N}
    sz = sz isa Number ? ntuple(_ -> sz, N) : Tuple(sz)
    c = center isa Number ? (center,) : Tuple(center)
    xs = coordinates(g)
    inside = ntuple(i -> abs.(xs[i] .- c[i]) .< sz[i] / 2, N)
    _outer_and(inside)
end

"""
    ball_mask(grid, radius; center=center(grid)) -> BitArray

Nodes strictly inside a disk (2D) or interval (1D) of the given `radius`.
"""
function ball_mask(g::Grid{N}, radius; center = center(g)) where {N}
    c = center isa Number ? (center,) : Tuple(center)
    xs = coordinates(g)
    BitArray([sum(abs2(xs[d][I[d]] - c[d]) for d in 1:N) < radius^2 for I in CartesianIndices(g.n)])
end

"""
    annulus_mask(grid, r_inner, r_outer; center=center(grid)) -> BitArray

Nodes with `r_inner ≤ r < r_outer` from `center` (a ring in 2D, two intervals in 1D).
"""
function annulus_mask(g::Grid{N}, r_inner, r_outer; center = center(g)) where {N}
    ball_mask(g, r_outer; center) .& .!ball_mask(g, r_inner; center)
end

"""
    pml_mask(grid) -> BitArray

Nodes lying inside the PML.
"""
function pml_mask(g::Grid{N}) where {N}
    xs = coordinates(g)
    inner = ntuple(i -> 0 .<= xs[i] .<= g.L[i], N)
    .!_outer_and(inner)
end

# Outer product under `&` of one Bool vector per axis (x fastest), in any dimension.
_outer_and(v::NTuple{N, AbstractVector}) where {N} =
    BitArray([all(v[d][I[d]] for d in 1:N) for I in CartesianIndices(length.(v))])

"""
    point_source(grid, point; amplitude=1) -> Vector

Discrete point source of total `amplitude` at `point` (or at a given `CartesianIndex`).
On a node it is that node alone; between nodes it is shared among the surrounding nodes by
multilinear weights, so a source on a symmetry plane (e.g. the centre of a grid with an even
number of nodes) stays symmetric and symmetry reduction applies. The amplitude is *not*
divided by the cell volume, consistent with paper-v1; normalize LDOS by
[`vacuum_ldos`](@ref) to get enhancements.
"""
function point_source(g::Grid{N}, p; amplitude = 1.0) where {N}
    b = zeros(typeof(float(amplitude)), size(g))
    if p isa CartesianIndex
        b[p] = amplitude
        return vec(b)
    end
    p = p isa Number ? (p,) : Tuple(p)
    length(p) == N || throw(DimensionMismatch("point has $(length(p)) coordinates, grid has $N"))
    # per axis: the node below and the fraction toward the next one, snapped to 0 or ½ when
    # within round-off (a point on a node or exactly midway gives exact, symmetric weights)
    axes = ntuple(N) do i
        t = clamp((p[i] + g.dpml) / g.h[i], 1, g.n[i])
        i0 = min(floor(Int, t), g.n[i] - 1)
        f = t - i0
        f = abs(f) < 1e-9 ? 0.0 : abs(f - 1) < 1e-9 ? 1.0 : abs(f - 0.5) < 1e-9 ? 0.5 : f
        g.n[i] == 1 ? ((1, 1.0),) : ((i0, 1 - f), (i0 + 1, f))
    end
    for corner in Iterators.product(axes...)
        w = prod(last, corner)
        w == 0 || (b[CartesianIndex(first.(corner))] += amplitude * w)
    end
    vec(b)
end
