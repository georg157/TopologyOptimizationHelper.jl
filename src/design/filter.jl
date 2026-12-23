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
