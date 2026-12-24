"""
    gradient_matrices(grid, mask) -> (G₁, …, G_N)

Finite-difference spatial-gradient operators on the design nodes: central differences
where both neighbors are in the mask, one-sided otherwise, zero for isolated nodes.
One operator per axis (`(Gx,)` in 1D, `(Gx, Gy)` in 2D, `(Gx, Gy, Gz)` in 3D).
"""
function gradient_matrices(g::Grid{N}, mask::AbstractArray{Bool}) where {N}
    cart = CartesianIndices(size(g))
    lin = LinearIndices(size(g))
    pos = zeros(Int, length(g))
    idx = findall(vec(mask))
    pos[idx] .= 1:length(idx)
    n, xs = length(idx), coordinates(g)
    design_node(I) = I === nothing ? 0 : pos[lin[I]]
    function build(axis)
        rows, cols, vals = Int[], Int[], Float64[]
        for (i, gi) in enumerate(idx)
            I = cart[gi]
            h = g.h[axis] * g.scales(ntuple(d -> xs[d][I[d]], N))[axis]
            jp, jm = design_node(_neighbor(g, I, axis, 1)), design_node(_neighbor(g, I, axis, -1))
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
    ntuple(build, N)
end
