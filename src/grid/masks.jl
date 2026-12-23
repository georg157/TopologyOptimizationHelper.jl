# Boolean masks over the grid's nodes: boxes, balls, rings and the PML.

"""
    box_mask(grid, size; center=center(grid)) -> BitArray

Marks the nodes strictly inside a box. `size` is a number, or a tuple with one length per axis.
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

Marks the nodes strictly inside a ball (a disk in 2D, an interval in 1D).
"""
function ball_mask(g::Grid{N}, radius; center = center(g)) where {N}
    c = center isa Number ? (center,) : Tuple(center)
    xs = coordinates(g)
    BitArray([sum(abs2(xs[d][I[d]] - c[d]) for d in 1:N) < radius^2 for I in CartesianIndices(g.n)])
end

"""
    annulus_mask(grid, r_inner, r_outer; center=center(grid)) -> BitArray

Marks the nodes at a distance `r_inner ≤ r < r_outer` from `center`: a ring in 2D, a shell in 3D.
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
