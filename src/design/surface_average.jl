# The average of a material coefficient a(ε) in pixels cut by a surface, for a field with a direction. Along the surface the
# field sees the mean ⟨a⟩, across it 1/⟨1/a⟩, so with the unit normal n of the surface the coefficient is the tensor
#
#     ⟨a⟩ − T,    T = (⟨a⟩ − 1/⟨1/a⟩) n nᵀ .
#
# - 3D Maxwell: a = ε, field E.
# - H_z and pressure waves, −∇·(a∇v): a = 1/ε or 1/ρ, field ∇v.
# - E_z in 2D and optics in 1D: E is along every surface, T E = 0, and only ⟨ε⟩ is left. That is `permittivity`.
#
# Component c of the field lives on the links between neighboring nodes along axis c. ⟨a⟩ and T_cc are evaluated there, and
# T_ab, a ≠ b, which couples links that meet at a node, on the nodes. All come from the smooth density ρ̃ by the projection of
# the design, with the same fill, radius, β and η as `permittivity`.

# The links between two design nodes, their weights on the design nodes, and the axis of each. `average` (links × nodes) is
# the mean over the two nodes of a link, the links of axis 1 first
const _DesignLinks = Tuple{Vector{Int}, SparseMatrixCSC{Float64, Int}, Vector{Int}}
_design_links(d::DesignRegion, average) =
    (d.links[] === nothing && (d.links[] = _find_design_links(d, average)); d.links[]::_DesignLinks)
function _find_design_links(d::DesignRegion{N}, average) where {N}
    weights = average[:, d.indices]
    inside = findall(>(1 - 1e-9), vec(sum(weights; dims = 2)))
    last_link = cumsum([(d.grid.n[c] + 1) * length(d.grid) ÷ d.grid.n[c] for c in 1:N])
    inside, weights[inside, :], searchsortedfirst.(Ref(last_link), inside)
end

# (⟨a⟩, T/|∇ρ̃|²) with their derivatives in ρ̃ and |∇ρ̃|², where a = value(ε), da/dε = slope(ε)
function _averages(d::DesignRegion, ρ̃, ∇ρ̃, (value, slope))
    ε(ρ) = d.ε_min + (d.ε_max - d.ε_min) * ρ
    a, a′ = ρ -> value(ε(ρ)), ρ -> slope(ε(ρ)) * (d.ε_max - d.ε_min)
    _mean_and_excess.(Ref(d.projection), ρ̃, sum(abs2.(v) for v in ∇ρ̃), d.pixel_radius, a, a′)
end
_density_gradient(d::DesignRegion{N}, ρ̃) where {N} =
    uses_spatial_gradient(d.projection) ? [G * ρ̃ for G in d.G] : [zero(ρ̃) for _ in 1:N]

"""
    surface_average(design, p, average, coefficient) -> [⟨a⟩; T_cc; T_ab...]

The coefficient `a(ε)` of a design in its wave equation: `⟨a⟩` and `T_cc` on every link, then each `T_ab` on every node.
`coefficient` is the pair of functions `(a, da/dε)`. A link that leaves the design takes the mean of its two nodes.
"""
function surface_average(d::DesignRegion{N}, p, average, coefficient) where {N}
    pairs = _axis_pairs(Val(N))
    links, weights, axis = _design_links(d, average)
    ρ̃ = filtered_density(d, p)
    ∇ρ̃ = _density_gradient(d, ρ̃)
    ∇ρ̃_links = [weights * v for v in ∇ρ̃]
    on_links = _averages(d, weights * ρ̃, ∇ρ̃_links, coefficient)
    on_nodes = _averages(d, ρ̃, ∇ρ̃, coefficient)
    mean = ComplexF64.(average * coefficient[1].(permittivity(d, p)))
    mean[links] .= (m[1] for (m, _) in on_links)
    diagonal = zeros(ComplexF64, size(average, 1))
    diagonal[links] .= [t[1] * ∇ρ̃_links[c][i]^2 for (i, (c, (_, t))) in enumerate(zip(axis, on_links))]
    off_diagonal = zeros(ComplexF64, length(d.grid), length(pairs))
    for (k, (a, b)) in enumerate(pairs)
        off_diagonal[d.indices, k] .= [t[1] for (_, t) in on_nodes] .* ∇ρ̃[a] .* ∇ρ̃[b]
    end
    [mean; diagonal; vec(off_diagonal)]
end

"""
    surface_average_vjp(design, p, average, coefficient, g) -> ∂f/∂p

Pull back the derivative `g` of f with respect to `surface_average(design, p, average, coefficient)`.
"""
function surface_average_vjp(d::DesignRegion{N}, p, average, coefficient, g) where {N}
    pairs, n_links = _axis_pairs(Val(N)), size(average, 1)
    links, weights, axis = _design_links(d, average)
    ρ̃ = filtered_density(d, p)
    ∇ρ̃ = _density_gradient(d, ρ̃)
    ∇ρ̃_links = [weights * v for v in ∇ρ̃]
    on_links = _averages(d, weights * ρ̃, ∇ρ̃_links, coefficient)
    # links that leave the design: through ε on the nodes
    g_outer = g[1:n_links]
    g_outer[links] .= 0
    gp = design_vjp(d, p, (transpose(average) * g_outer) .* coefficient[2].(permittivity(d, p)))
    # ∂f/∂ρ̃ and ∂f/∂(|∇ρ̃|²) on the links, and ∂f/∂(T_cc/|∇ρ̃|²)
    g_mean, g_diagonal = g[links], g[n_links .+ links]
    g_excess = g_diagonal .* [∇ρ̃_links[c][i]^2 for (i, c) in enumerate(axis)]
    pull(k) = [real(gm * m[k] + gt * t[k]) for (gm, gt, (m, t)) in zip(g_mean, g_excess, on_links)]
    gρ̃, g_norm = weights' * pull(2), pull(3)
    g∇ρ̃ = map(1:N) do c
        own = [a == c ? real(gt * t[1]) : 0.0 for (a, gt, (_, t)) in zip(axis, g_diagonal, on_links)]
        weights' * (2 .* (g_norm .+ own) .* ∇ρ̃_links[c])
    end
    if !isempty(pairs)
        on_nodes = _averages(d, ρ̃, ∇ρ̃, coefficient)
        g_off = reshape(g[(2n_links + 1):end], :, length(pairs))[d.indices, :]
        g_excess_nodes = sum(g_off[:, k] .* ∇ρ̃[a] .* ∇ρ̃[b] for (k, (a, b)) in enumerate(pairs))
        gρ̃ .+= [real(gt * t[2]) for (gt, (_, t)) in zip(g_excess_nodes, on_nodes)]
        for c in 1:N
            g∇ρ̃[c] .+= [2real(gt * t[3]) for (gt, (_, t)) in zip(g_excess_nodes, on_nodes)] .* ∇ρ̃[c]
            for (k, (a, b)) in enumerate(pairs)
                c in (a, b) || continue
                g∇ρ̃[c] .+= [real(gt * t[1]) for (gt, (_, t)) in zip(g_off[:, k], on_nodes)] .* ∇ρ̃[a + b - c]
            end
        end
    end
    uses_spatial_gradient(d.projection) && (gρ̃ .+= sum(G' * v for (G, v) in zip(d.G, g∇ρ̃)))
    gp .+ d.S' * (d.W' * gρ̃)
end
