# The material a vector field on the edges of the grid needs (3D). A field along a surface sees the mean ⟨ε⟩, a
# field across it sees 1/⟨1/ε⟩, so with the unit normal n of the surface the permittivity is the tensor
#
#     ⟨ε⟩ − T,    T = (⟨ε⟩ − 1/⟨1/ε⟩) n nᵀ .
#
# In 1D and for E_z in 2D the field is along every surface (T E = 0) and only ⟨ε⟩ is left: `permittivity`.
# ⟨ε⟩ and T come from the smooth density ρ̃ by the projection of the design, with the same fill, radius, β and η as in
# 1D and 2D, each at the point where the scheme uses it: ⟨ε⟩ and T_cc on the edges along c, and T_ab, a ≠ b, which
# couples edges that meet at a node, on the nodes.

const _OFF_DIAGONAL = ((2, 3), (1, 3), (1, 2))

# The edges between two design nodes, their weights on the design nodes, and the axis each lies along
const _InnerEdges = Tuple{Vector{Int}, SparseMatrixCSC{Float64, Int}, Vector{Int}}
_inner_edges(d::DesignRegion{3}, average) =
    (d.edges[] === nothing && (d.edges[] = _find_inner_edges(d, average)); d.edges[]::_InnerEdges)
function _find_inner_edges(d, average)
    A = average[:, d.indices]
    inner = findall(>(1 - 1e-9), vec(sum(A; dims = 2)))
    last = cumsum([(d.grid.n[c] + 1) * length(d.grid) ÷ d.grid.n[c] for c in 1:3])
    inner, A[inner, :], searchsortedfirst.(Ref(last), inner)
end

"""
    edge_material(design, p, average) -> [ε; T_cc; T_yz; T_xz; T_xy]

The mean permittivity `ε` and `T_cc` on every edge, and the off-diagonal components of `T` on every node. `average`
(edges × nodes) is the mean of the two nodes of each edge. An edge that leaves the design takes the mean `ε` of its nodes.
"""
function edge_material(d::DesignRegion{3}, p, average)
    N, x̃ = length(d.grid), filtered_density(d, p)
    inner, A, axis = _inner_edges(d, average)
    ε, Td, T = average * permittivity(d, p), zeros(ComplexF64, size(average, 1)), zeros(ComplexF64, N, 3)
    P, R = Ref(d.projection), d.pixel_radius
    if !uses_spatial_gradient(d.projection)
        ε[inner] .= d.ε_min .+ (d.ε_max - d.ε_min) .* first.(_project.(P, A * x̃, 0.0, R))
        return [ε; Td; vec(T)]
    end
    ∇ = [G * x̃ for G in d.G]
    A∇ = [A * v for v in ∇]
    h2 = sum(abs2.(v) for v in A∇)
    ε[inner] .= d.ε_min .+ (d.ε_max - d.ε_min) .* first.(_project.(P, A * x̃, h2, R))
    Td[inner] .= first.(_excess.(P, A * x̃, h2, R, d.ε_min, d.ε_max)) .* [A∇[c][i]^2 for (i, c) in enumerate(axis)]
    u = first.(_excess.(P, x̃, sum(abs2.(v) for v in ∇), R, d.ε_min, d.ε_max))
    for (k, (a, b)) in enumerate(_OFF_DIAGONAL)
        T[d.indices, k] .= u .* ∇[a] .* ∇[b]
    end
    [ε; Td; vec(T)]
end

"""
    edge_material_vjp(design, p, average, g) -> ∂f/∂p

Pull back the derivative `g` of f with respect to `edge_material(design, p, average)`.
"""
function edge_material_vjp(d::DesignRegion{3}, p, average, g)
    ne, x̃, Δ = size(average, 1), filtered_density(d, p), d.ε_max - d.ε_min
    inner, A, axis = _inner_edges(d, average)
    outer = g[1:ne]
    outer[inner] .= 0
    gp = design_vjp(d, p, transpose(average) * outer)        # edges that leave the design: through ε on the nodes
    gρ̂, gT = real.(g[inner] .* Δ), reshape(g[(2ne + 1):end], :, 3)[d.indices, :]
    P, R = Ref(d.projection), d.pixel_radius
    if !uses_spatial_gradient(d.projection)
        J = _project.(P, A * x̃, 0.0, R)
        return gp .+ d.S' * (d.W' * (A' * (getindex.(J, 2) .* gρ̂)))
    end
    ∇ = [G * x̃ for G in d.G]
    A∇ = [A * v for v in ∇]
    h2 = sum(abs2.(v) for v in A∇)
    J, U = _project.(P, A * x̃, h2, R), _excess.(P, A * x̃, h2, R, d.ε_min, d.ε_max)
    V = _excess.(P, x̃, sum(abs2.(v) for v in ∇), R, d.ε_min, d.ε_max)
    t = g[ne .+ inner]
    s = t .* [A∇[c][i]^2 for (i, c) in enumerate(axis)]
    q = sum(gT[:, k] .* ∇[a] .* ∇[b] for (k, (a, b)) in enumerate(_OFF_DIAGONAL))
    gx̃ = A' * (getindex.(J, 2) .* gρ̂ .+ real.(s .* getindex.(U, 2))) .+ real.(q .* getindex.(V, 2))
    for c in 1:3
        along = 2 .* (axis .== c) .* real.(t .* first.(U))
        g∇ = A' * ((2 .* (getindex.(J, 3) .* gρ̂ .+ real.(s .* getindex.(U, 3))) .+ along) .* A∇[c])
        g∇ .+= 2 .* real.(q .* getindex.(V, 3)) .* ∇[c]
        for (k, (a, b)) in enumerate(_OFF_DIAGONAL)
            c in (a, b) && (g∇ .+= real.(first.(V) .* gT[:, k]) .* ∇[a + b - c])
        end
        gx̃ .+= d.G[c]' * g∇
    end
    gp .+ d.S' * (d.W' * gx̃)
end
