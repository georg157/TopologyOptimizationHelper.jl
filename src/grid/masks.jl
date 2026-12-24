# Boolean masks over the grid's nodes: boxes, balls and rings.

# A node on the edge is outside. Without the margin, round-off could put it inside on one side only, and the mask would
# not be symmetric.
_margin(g::Grid) = 1e-9 * minimum(g.h)

"""
    box_mask(grid, size; center=center(grid)) -> BitArray

Marks the nodes strictly inside a box. `size` is a number, or a tuple with one length per axis.
"""
function box_mask(g::Grid{N}, sz; center = center(g)) where {N}
    g.edges[1] === :radius &&
        g.edges[end] !== :periodic &&
        throw(ArgumentError("a box is not circularly symmetric: use ball_mask, annulus_mask or cylinder_mask"))
    sz = sz isa Number ? ntuple(_ -> sz, N) : _point(g, sz)
    c, e = g.position(_point(g, center)), _margin(g)
    BitArray([all(abs(x[d] - c[d]) < sz[d] / 2 - e for d in 1:N) for x in _positions(g)])
end

"""
    ball_mask(grid, radius; center=center(grid)) -> BitArray

Marks the nodes strictly inside a ball (a disk in 2D, an interval in 1D).
"""
function ball_mask(g::Grid{N}, radius; center = center(g)) where {N}
    c, e = g.position(_point(g, center)), _margin(g)
    BitArray([sqrt(sum(abs2(x[d] - c[d]) for d in eachindex(c))) < radius - e for x in _positions(g)])
end

"""
    cylinder_mask(grid, radius, height; center=center(grid)) -> BitArray

Marks the nodes strictly inside a cylinder along z, on a 3D [`Grid`](@ref) or a [`CylindricalGrid`](@ref).
"""
function cylinder_mask(g::Grid, radius, height; center = center(g))
    c, e = g.position(_point(g, center)), _margin(g)
    length(c) == 3 || throw(ArgumentError("cylinder_mask needs a 3D grid"))
    BitArray([hypot(x[1] - c[1], x[2] - c[2]) < radius - e && abs(x[3] - c[3]) < height / 2 - e for x in _positions(g)])
end

"""
    annulus_mask(grid, r_inner, r_outer; center=center(grid)) -> BitArray

Marks the nodes at a distance `r_inner ≤ r < r_outer` from `center`: a ring in 2D, a shell in 3D.
"""
function annulus_mask(g::Grid{N}, r_inner, r_outer; center = center(g)) where {N}
    ball_mask(g, r_outer; center) .& .!ball_mask(g, r_inner; center)
end
