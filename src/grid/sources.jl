# Point sources on the grid's nodes.

"""
    point_source(grid, point; amplitude=1) -> Vector

Discrete point source of total `amplitude` at `point` (or at a given `CartesianIndex`).
On a node it is that node alone; between nodes it is shared among the surrounding nodes by
multilinear weights, so a source on a symmetry plane (e.g. the centre of a grid with an even
number of nodes) stays symmetric and symmetry reduction applies. The amplitude is *not*
divided by the cell volume, consistent with the published paper code; normalize LDOS by
`vacuum_ldos` to get enhancements.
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
