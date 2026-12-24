# Point sources on the grid's nodes.

# Sharing between nodes keeps a source on a symmetry plane symmetric (e.g. at the center of a grid with an even number of
# nodes), so that symmetry reduction applies. The amplitude is not divided by the cell volume, as in the published paper
# code; `vacuum_ldos` normalizes the LDOS.
"""
    point_source(grid, point; amplitude=1) -> Vector

Point source at `point`, given as coordinates or as a `CartesianIndex`. Between nodes, the amplitude is shared
among the surrounding nodes by multilinear interpolation. The point must lie in the box. On a [`PolarGrid`](@ref), `point` is `(r, φ)`.
"""
function point_source(g::Grid{N}, p; amplitude = 1.0) where {N}
    b = zeros(typeof(float(amplitude)), size(g))
    if p isa CartesianIndex
        b[p] = amplitude
        return _per_volume!(vec(b), g)
    end
    p = _point(g, p)
    _check_in_box(g, p)
    # per axis: the node below and the fraction toward the next one, snapped to 0 or ½ when
    # within round-off (a point on a node or exactly midway gives exact, symmetric weights)
    axes = ntuple(N) do i
        t = _node_number(g, i, p[i])
        periodic = g.edges[i] === :periodic
        t = periodic ? t : clamp(t, 1, g.n[i])
        i0 = periodic ? floor(Int, t) : min(floor(Int, t), g.n[i] - 1)
        f = t - i0
        f = abs(f) < 1e-9 ? 0.0 : abs(f - 1) < 1e-9 ? 1.0 : abs(f - 0.5) < 1e-9 ? 0.5 : f
        node(k) = periodic ? mod1(k, g.n[i]) : k
        g.n[i] == 1 ? ((1, 1.0),) : ((node(i0), 1 - f), (node(i0 + 1), f))
    end
    for corner in Iterators.product(axes...)
        w = prod(last, corner)
        w == 0 || (b[CartesianIndex(first.(corner))] += amplitude * w)
    end
    for axis in findall(==(:center), g.edges)                    # between the first node and the one across the center
        near = 2p[axis] / g.h[axis]
        _rings(g) || near >= 1 || (b = _shared_across(b, g, axis, near))
    end
    _per_volume!(vec(b), g)
end

# `near` is 0 at the center and 1 at the first node. The value at the center is the mean over the first nodes that meet there: all angles
# of a polar grid, two of an elliptic one.
function _shared_across(b, g::Grid, axis, near)
    first_nodes = collect(first(eachslice(CartesianIndices(b); dims = axis)))
    at_center = [g.position(ntuple(a -> a == axis ? 0.0 : coordinates(g)[a][I[a]], ndims(g))) for I in first_nodes]
    shared = near .* b
    for (node, x) in zip(first_nodes, at_center)
        meeting = first_nodes[[hypot((y .- x)...) < 1e-9 for y in at_center]]
        shared[node] += (1 - near) * sum(b[meeting]) / length(meeting)
    end
    shared
end

# Unknowns are √V u, V the volume factor of a node (waves/pml.jl), and the source of amplitude 1 per unit volume is √V/V
_per_volume!(b, g::Grid) = _cartesian(g) && _even(g) ? b : b ./= sqrt.(vec(_volume_factor(g)))
