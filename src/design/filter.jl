"""
    conic_filter_matrix(grid, mask, radius, nodes = 1:count(mask)) -> SparseMatrixCSC

Row-normalized conic ("hat") filter `w(r) = max(0, 1 − r/radius)` coupling design nodes
within `radius` of each other. Rows are normalized over in-mask neighbors only, so the
filter neither wraps around nor leaks into fixed regions. On a polar grid each node weighs with the area of its cell.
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

# The same filter from the positions of the nodes. The node of a radial grid stands for a ring, spread out here as points, so a
# radial design is filtered like the same design on a polar grid.
function _conic_filter_by_position(g::Grid, mask, radius, nodes)
    idx = findall(vec(mask))
    x, volume = _positions(g)[idx], _volume_factor(g)[idx]
    ring(r) = (m = ceil(Int, 8π * r / g.h[1]);
    [(r * cos(φ), r * sin(φ)) for φ in range(0, 2π, m + 1)[1:m]])
    bin(p) = floor.(Int, p ./ radius)              # a node sees only its own bin and those around it
    points = Dict{NTuple{2, Int}, Vector{Tuple{NTuple{2, Float64}, Int, Float64}}}()
    for j in eachindex(idx)
        spread = _radial(g) ? ring(x[j][1]) : [x[j]]
        for p in spread
            push!(get!(points, bin(p), []), (p, j, volume[j] / length(spread)))
        end
    end
    rows, cols, vals = Int[], Int[], Float64[]
    for (i, node) in enumerate(nodes),
        o in Iterators.product(-1:1, -1:1),
        (p, j, v) in get(points, bin(x[node]) .+ o, ())

        w = 1 - hypot((x[node] .- p)...) / radius
        w > 0 || continue
        push!(rows, i)
        push!(cols, j)
        push!(vals, w * v)
    end
    W = sparse(rows, cols, vals, length(nodes), length(idx))
    Diagonal(1 ./ vec(sum(W; dims = 2))) * W
end
