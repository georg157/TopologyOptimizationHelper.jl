# Cartesian finite-difference grids with a PML on every side.
#
# Layout: the computational box [0, L + 2dpml] along each axis has homogeneous
# Dirichlet walls at both ends and `n` interior nodes, n = round((L + 2dpml) * resolution),
# spacing h = (L + 2dpml) / (n + 1). Coordinates are reported shifted by -dpml, so the
# physical (non-PML) region is roughly [0, L]. This matches the discretization of the
# published paper code exactly, so results stay comparable.
#
# Multi-dimensional fields are stored as plain Julia arrays of size `size(grid)`
# (x fastest), and flattened with `vec` for the sparse linear algebra.

# PML defaults, measured: Rpml = 1e-8 reflects less than a steeper 1e-20 at every resolution (finite differences
# reflect the steeper grading). Amplitude reflection at dpml = 0.5: 1.5e-3 at resolution 10, 4e-5 at 20. A thinner
# dpml = 0.3 reflects more (7e-4 at 20) but gave the LDOS and Q of an optimized 2D cavity (Q 7×10⁴, resolution 30) to
# 0.05%, with 15% fewer nodes (about 35% in 3D): a fair choice for large runs at resolution ≥ 20.
"""
    Grid(L; resolution=20, dpml=0.5, Rpml=1e-8)
    Grid((Lx, Ly); resolution=20, dpml=0.5, Rpml=1e-8)
    Grid((Lx, Ly, Lz); resolution=20, dpml=0.5, Rpml=1e-8)

Uniform Cartesian grid in 1D, 2D or 3D, surrounded by a perfectly matched layer (PML).

- `L`, `Lx`, `Ly`, `Lz`: size of the domain without the PML. With `ω = 2π`, lengths are in vacuum wavelengths.
- `resolution`: nodes per unit length.
- `dpml`: thickness of the PML on every side.
- `Rpml`: round-trip power reflection the PML is designed for, at normal incidence.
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
    center(grid) -> NTuple

Coordinates of the center of the grid.
"""
center(g::Grid{N}) where {N} = ntuple(i -> (g.n[i] + 1) * g.h[i] / 2 - g.dpml, N)

"""
    nearest_index(grid, point) -> CartesianIndex

Index of the node closest to `point` (a number in 1D or a tuple). The point must lie in the box, PML included.
"""
function nearest_index(g::Grid{N}, p) where {N}
    p = _point(g, p)
    _check_in_box(g, p)
    CartesianIndex(ntuple(i -> clamp(round(Int, (p[i] + g.dpml) / g.h[i]), 1, g.n[i]), N))
end

# `p` as a tuple with one coordinate per axis
function _point(::Grid{N}, p) where {N}
    p = p isa Number ? (p,) : Tuple(p)
    length(p) == N || throw(DimensionMismatch("got $(length(p)) coordinates, the grid has $N"))
    p
end

_check_in_box(g::Grid, p) =
    all(@. -g.dpml <= p <= g.L + g.dpml) || throw(ArgumentError("the point $p is outside the simulation box"))

# The pairs of different axes: the off-diagonal entries of a symmetric tensor
_axis_pairs(::Val{1}) = ()
_axis_pairs(::Val{2}) = ((1, 2),)
_axis_pairs(::Val{3}) = ((2, 3), (1, 3), (1, 2))
