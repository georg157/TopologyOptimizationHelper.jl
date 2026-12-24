# The PML-stretched Laplacian and its pieces, in 1D, 2D and 3D.
#
# Curvilinear grids. Where a unit step along axis a has the length sₐ and V = Πs is the volume factor,
# −∇² = −V⁻¹ Σₐ ∂ₐ (V/sₐ²) ∂ₐ. For the unknown √V u this is Σₐ GₐᵀGₐ with Gₐ = √(V/sₐ²) ∂ₐ V^{-1/2}: complex symmetric, and the
# mass stays diag(ε). The PML does the same with complex lengths, so s and V are taken at the stretched coordinates.

# σ(ξ) = σ₀ ξ² over a layer of depth d, with σ₀ chosen so that the round-trip power
# reflection at normal incidence is R:  exp(-4 ∫σ/c) = R  ⇒  σ₀ = -3 ln R / (4 d³).
# In coordinates with steps of length s at the edge, d is the depth in the coordinate and the integral has one more s = dpml/d.
pml_strength(g::Grid, axis) = -3log(g.Rpml) / (4 * g.pml[axis]^2 * g.dpml)

function _pml_sigma(ξ, g::Grid, axis)
    d, σ₀, Ltot = g.pml[axis], pml_strength(g, axis), g.L[axis] + 2g.pml[axis]
    ξ < d ? σ₀ * (d - ξ)^2 : ξ > Ltot - d ? σ₀ * (ξ - (Ltot - d))^2 : 0.0
end

# Difference along one axis, links × nodes. Where the spacing is uneven the unknown is √w u, with w the width of a node's cell, so
# −∂² = w^{-1/2} Dᵀ l⁻¹ D w^{-1/2} is symmetric, with l the length of a link. √(h h) = h exactly: an even axis has ±1/h.
function _difference(g::Grid, axis::Integer)
    n = g.n[axis]
    entry(link, node) = inv(sqrt(_link_length(g, axis, link) * _cell_width(g, axis, node)))
    spdiagm(n + 1, n, -1 => [-entry(i, i) for i in 1:n], 0 => [entry(i - 1, i) for i in 1:n])
end

"""
    second_derivative(grid, axis, ω_pml) -> SparseMatrixCSC{ComplexF64}

PML-stretched, symmetrized −∂²/∂x² along one axis with Dirichlet walls:
`S^{1/2} Dᵀ S′ D S^{1/2}`, where S = 1/(1 + iσ/ω_pml) is evaluated on nodes and S′ on
the staggered half-nodes. The similarity transform with S^{1/2} makes it complex
symmetric (the field is rescaled by S^{-1/2}, which equals 1 outside the PML).
"""
function second_derivative(g::Grid, axis::Integer, ω_pml::Real)
    n = g.n[axis]
    D = _difference(g, axis)
    s(ξ) = inv(1 + im * _pml_sigma(ξ, g, axis) / ω_pml)
    x = _from_wall(g, axis, 1:n)
    x′ = _from_wall(g, axis, (0:n) .+ 0.5)
    sqrtS = spdiagm(sqrt.(s.(x)))
    S′ = spdiagm(s.(x′))
    sqrtS * (transpose(D) * S′ * D) * sqrtS
end

# Σ_axes I ⊗ … ⊗ D_axis ⊗ … ⊗ I with x fastest (the last Kronecker factor), any dimension
function _axis_sum(g::Grid{N}, op) where {N}
    Is = [sparse(1.0I, n, n) for n in g.n]
    sum(1:N) do axis
        factors = [a == axis ? op(axis) : Is[a] for a in N:-1:1]
        reduce(kron, factors)
    end
end

"""
    laplacian(grid, ω_pml) -> SparseMatrixCSC{ComplexF64}

Discrete −∇² with PMLs on all sides (complex symmetric), acting on `vec` of an array of
`size(grid)` (x fastest).
"""
function laplacian(g::Grid, ω_pml::Real)
    _cartesian(g) && return _axis_sum(g, axis -> second_derivative(g, axis, ω_pml))
    G, _ = _gradient_and_average(g, ω_pml)
    sparse(transpose(G)) * G
end

# The coordinate x of axis `axis` stretched by the PML, and the stretch dx̃/dx. `i` counts nodes: i + ½ is the link after node i.
function _stretched(g::Grid, axis::Integer, i, ω_pml)
    h = g.h[axis]
    g.edges[axis] === :periodic && return complex((i - 0.5) * h), 1.0 + 0im
    if g.edges[axis] === :pml
        ξ = _from_wall(g, axis, i)
        d, far = g.pml[axis], g.L[axis] + g.pml[axis]
        depth = ξ < d ? ξ - d : ξ > far ? ξ - far : 0.0                # negative on the near side
        return ξ - d + im * pml_strength(g, axis) * depth^3 / 3ω_pml, 1 + im * _pml_sigma(ξ, g, axis) / ω_pml
    end
    r = (i - 0.5) * h
    depth, σ₀ = max(r - g.L[axis], 0), pml_strength(g, axis)
    r + im * σ₀ * depth^3 / 3ω_pml, 1 + im * σ₀ * depth^2 / ω_pml
end

# Symmetrized PML first difference along one axis: G = S′^{1/2} D S^{1/2} (links × nodes), so
# that −∂ₓ(c ∂ₓ) with link coefficients c is Gᵀ diag(c) G (complex symmetric). Also returns
# the link ← node averaging matrix (a link to the wall or to r = 0 sees only its one node).
function _first_difference(g::Grid, axis::Integer, ω_pml::Real)
    n = g.n[axis]
    if g.edges[axis] === :periodic         # link i joins the nodes i and i + 1
        o = fill(1 / g.h[axis], n)
        next = mod1.((1:n) .+ 1, n)
        D = sparse([1:n; 1:n], [next; 1:n], [o; -o], n, n)
        return D, sparse([1:n; 1:n], [next; 1:n], 0.5, n, n)
    end
    D = _difference(g, axis)
    s(i) = inv(_stretched(g, axis, i, ω_pml)[2])
    G = spdiagm(sqrt.(s.((0:n) .+ 0.5))) * D * spdiagm(sqrt.(s.(1:n)))
    G, _link_average(n)
end

# Mean over the two nodes of a link. The first and the last link have one node.
function _link_average(n::Integer)
    average = spdiagm(n + 1, n, -1 => fill(0.5, n), 0 => fill(0.5, n))
    average[1, 1] = 1.0
    average[n + 1, n] = 1.0
    average
end

# A wave that crosses the PML and comes back keeps exp(−4ω Im ∫ds) of its power, with s the stretched length. That is Rpml on a straight
# axis. Where a map bends, too strong a PML turns the wave back instead.
function _check_pml(g::Grid{N}, ω_pml) where {N}
    stretched(I) = ntuple(a -> _stretched(g, a, I[a], ω_pml), N)
    outside(I, a) = !isreal(last(_stretched(g, a, I[a], ω_pml)))
    for axis in findall(!=(:periodic), g.edges),
        line in eachslice(CartesianIndices(size(g)); dims = Tuple(setdiff(1:N, axis)))

        any(a -> a != axis && outside(first(line), a), 1:N) && continue
        length_in(I) = (q = stretched(I); g.h[axis] * imag(g.scales(first.(q))[axis] * last(q[axis])))
        middle = length(line) ÷ 2
        for side in (line[1:middle], line[(middle + 1):end])
            layer = filter(I -> outside(I, axis), side)
            isempty(layer) && continue
            exp(-4ω_pml * sum(length_in, layer)) <= max(1e-3, 10g.Rpml) || throw(
                ArgumentError("the PML reflects in these coordinates at ω_pml = $ω_pml: use a larger domain or Rpml"),
            )
        end
    end
end

# A center can be a line, as between the foci of an ellipse. The first link of a :center axis then joins the first node to the one across,
# and is there twice, once from each side. Where the center is a point that link has no width and stays as it is.
function _join_across(G, g::Grid, axis, widths, nodes)
    link = LinearIndices(ntuple(a -> a == axis ? _n_links(g, a) : g.n[a], ndims(g)))
    node = LinearIndices(size(g))
    G = copy(G)
    for I in first(eachslice(CartesianIndices(size(g)); dims = axis))
        l, i, j = link[I], node[I], node[_neighbor(g, I, axis, -1)]
        abs(widths[l]) < 1e-6 && continue
        G[l, i] /= √2
        G[l, j] = -G[l, i] * nodes[j, j] / nodes[i, i]
    end
    G
end

# The gradient on the links of every axis (x fastest in every block), so that GᵀG = −∇², and the link ← node average
function _gradient_and_average(g::Grid{N}, ω_pml) where {N}
    _cartesian(g) || _check_pml(g, ω_pml)
    at(i...) = g.scales(ntuple(a -> _stretched(g, a, i[a], ω_pml)[1], N))
    nodes =
        _cartesian(g) ? nothing : spdiagm([1 / sqrt(prod(at(i...))) for i in Iterators.product(Base.OneTo.(g.n)...)][:])
    blocks = map(1:N) do axis
        G1, a1 = _first_difference(g, axis, ω_pml)
        Is = [sparse(1.0I, n, n) for n in g.n]
        G = reduce(kron, [a == axis ? G1 : Is[a] for a in N:-1:1])
        average = reduce(kron, [a == axis ? sparse(a1) : Is[a] for a in N:-1:1])
        if nodes !== nothing
            first_link = g.edges[axis] === :periodic ? 1.5 : 0.5
            along(a) = a == axis ? first_link .+ (0:(_n_links(g, a) - 1)) : 1:g.n[a]
            links = [(s = at(i...); sqrt(prod(s)) / s[axis]) for i in Iterators.product(ntuple(along, N)...)]
            G = spdiagm(vec(links)) * G * nodes
            g.edges[axis] === :center && !_rings(g) && (G = _join_across(G, g, axis, vec(links), nodes))
        end
        G, average
    end
    reduce(vcat, first.(blocks)), reduce(vcat, last.(blocks))
end
