# Moving a design to another grid.

"""
    transfer_design(from::DesignRegion, to::DesignRegion, p) -> p′

Design variables for `to` that reproduce the design `p` of `from` on another grid (e.g. a
finer resolution). The raw design field `x = S p` is interpolated multilinearly to the nodes
of `to`'s design region, using only nodes inside `from`'s region (weights renormalized), and
then averaged over `to`'s symmetry orbits: `p′ = (SᵀS)⁻¹ Sᵀ x′`. Both regions must lie in
the same physical frame (same PML width); the filter radius is physical, so the filtered
design is resolution-independent.
"""
function transfer_design(from::DesignRegion{N}, to::DesignRegion{N}, p::AbstractVector) where {N}
    gf, gt = from.grid, to.grid
    gf.dpml ≈ gt.dpml || throw(ArgumentError("the grids must have the same PML width"))
    x = zeros(gf.n)
    inside = falses(gf.n)
    x[from.indices] .= from.S * p
    inside[from.indices] .= true
    corners = CartesianIndices(ntuple(_ -> 0:1, N))
    xt = similar(to.indices, Float64)
    for (k, lin) in enumerate(to.indices)
        I = CartesianIndices(gt.n)[lin]
        # fractional coarse index of this node: coordinate = i·h − dpml
        f = ntuple(d -> (I[d] * gt.h[d]) / gf.h[d], N)
        i0 = ntuple(d -> clamp(floor(Int, f[d]), 1, gf.n[d] - 1), N)
        t = ntuple(d -> clamp(f[d] - i0[d], 0.0, 1.0), N)
        num = den = 0.0
        for c in corners
            J = CartesianIndex(ntuple(d -> i0[d] + c[d], N))
            inside[J] || continue
            w = prod(ntuple(d -> c[d] == 1 ? t[d] : 1 - t[d], N))
            num += w * x[J]
            den += w
        end
        xt[k] = den > 0 ? num / den : _nearest_inside(x, inside, f)
    end
    clamp.((to.S' * xt) ./ vec(sum(to.S; dims = 1)), 0, 1)
end

# value at the region node nearest to the fractional index f (for a node with no region
# neighbours, e.g. a finer grid's region reaching past the coarse region's edge)
function _nearest_inside(x, inside, f)
    best, d2 = 0.5, Inf
    for J in findall(inside)
        e = sum(abs2, Tuple(J) .- f)
        e < d2 && ((best, d2) = (x[J], e))
    end
    best
end
