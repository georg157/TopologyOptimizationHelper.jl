"""
    conic_filter_matrix(grid, mask, radius, nodes = 1:count(mask)) -> SparseMatrixCSC

Row-normalized conic ("hat") filter `w(r) = max(0, 1 − r/radius)` coupling design nodes
within `radius` of each other. Rows are normalized over in-mask neighbors only, so the
filter neither wraps around nor leaks into fixed regions. On a grid with a radius each node weighs with the volume of its cell.
`nodes` selects the design nodes whose filtered values are wanted, one row each.
"""
function conic_filter_matrix(g::Grid{N}, mask::AbstractArray{Bool}, radius::Real, nodes = 1:count(mask)) where {N}
    _cartesian(g) || return _conic_filter_by_position(g, mask, radius, nodes)
    cart = CartesianIndices(size(g))
    lin = LinearIndices(size(g))
    pos = zeros(Int, length(g))                 # grid linear index -> design index
    idx = findall(vec(mask))
    pos[idx] .= 1:length(idx)
    reach = ntuple(d -> floor(Int, radius / g.h[d]), N)
    offsets = CartesianIndices(ntuple(d -> (-reach[d]):reach[d], N))
    rows, cols, vals = Int[], Int[], Float64[]
    for (i, node) in enumerate(nodes)
        I = cart[idx[node]]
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
    W = sparse(rows, cols, vals, length(nodes), length(idx))
    s = vec(sum(W; dims = 2))
    Diagonal(1 ./ s) * W
end

# The same filter from the positions of the nodes, about 10 times as slow as counting nodes on an even grid. The node of a radial or cylindrical grid stands for a ring, so its weight is the mean
# over points around that ring: its design is filtered like the same design on a grid with every angle.
function _conic_filter_by_position(g::Grid, mask, radius, nodes)
    idx = findall(vec(mask))
    x, volume = _positions(g)[idx], _volume_factor(g)[idx]
    bin(p) = floor.(Int, p ./ radius)              # a node sees only its own bin and those around it
    bins = Dict{eltype(map(bin, x)), Vector{Int}}()
    foreach(j -> push!(get!(bins, bin(x[j]), Int[]), j), eachindex(x))
    weight = !_rings(g) ? _cone : (p, q, radius) -> _mean_cone(p, q, radius, ceil(Int, 8π * q[1] / g.h[1]))
    rows, cols, vals = Int[], Int[], Float64[]
    for (i, node) in enumerate(nodes),
        o in CartesianIndices(map(_ -> -1:1, g.position(center(g)))),
        j in get(bins, bin(x[node]) .+ Tuple(o), Int[])

        w = weight(x[node], x[j], radius)
        w > 0 || continue
        push!(rows, i)
        push!(cols, j)
        push!(vals, w * volume[j])
    end
    W = sparse(rows, cols, vals, length(nodes), length(idx))
    Diagonal(1 ./ vec(sum(W; dims = 2))) * W
end
_cone(p, q, radius) = max(0.0, 1 - hypot((p .- q)...) / radius)
# the mean of the cone at p over m points of the ring through q
function _mean_cone(p, q, radius, m)
    total = _cone(p, q, radius)
    for k in 1:(m ÷ 2)
        sine, cosine = sincospi(2k / m)
        w = _cone(p, (q[1] * cosine, q[1] * sine, q[3:end]...), radius)
        w > 0 || break                             # farther around the ring is farther away
        total += 2k == m ? w : 2w
    end
    total / m
end
