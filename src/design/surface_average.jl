# The average of a material coefficient a(ε) in pixels cut by a surface, for a field with a direction. Along the surface the
# field sees the mean ⟨a⟩, across it 1/⟨1/a⟩, so with the unit normal n of the surface the coefficient is the tensor
#
#     ⟨a⟩ − T,    T = (⟨a⟩ − 1/⟨1/a⟩) n nᵀ .
#
# - 3D Maxwell: a = ε, field E.
# - H_z and pressure waves, −∇·(a∇v): a = 1/ε or 1/ρ, field ∇v.
# - E_z in 2D and optics in 1D: E is along every surface, T E = 0, and only ⟨ε⟩ is left. That is `permittivity`.
# - Plane-stress elasticity: a = E, with a rule of its own (`surface_average_elastic`, waves/elasticity.jl).
#
# Component c of the field lives on the links between neighboring nodes along axis c. ⟨a⟩ and T_cc are evaluated there, and
# T_ab, a ≠ b, which couples links that meet at a node, on the nodes. All come from the smooth density ρ̃ by the projection of
# the design, with the same fill, radius, β and η as `permittivity`.

# The rows of `average` (points × nodes: a link or cell and the mean over its nodes) with only design nodes, and their weights
const _DesignPoints = Tuple{SparseMatrixCSC{Float64, Int}, Vector{Int}, SparseMatrixCSC{Float64, Int}}
function _design_points(d::DesignRegion, average)
    if d.points[] === nothing || first(d.points[]) !== average      # another wave equation has other points
        weights = average[:, d.indices]
        inside = findall(>(1 - 1e-9), vec(sum(weights; dims = 2)))
        d.points[] = (average, inside, weights[inside, :])
    end
    _, inside, weights = d.points[]::_DesignPoints
    inside, weights
end
# the axis of each link, those of axis 1 first
_link_axis(g::Grid, links) = searchsortedfirst.(Ref(_last_links(g)), links)

# (⟨a⟩, T/|∇ρ̃|²) with their derivatives in ρ̃ and |∇ρ̃|², where a = value(ε), da/dε = slope(ε)
function _averages(d::DesignRegion, ρ̃, ∇ρ̃, (value, slope), pixel_radius)
    ε(ρ) = d.ε_min + (d.ε_max - d.ε_min) * ρ
    a, a′ = ρ -> value(ε(ρ)), ρ -> slope(ε(ρ)) * (d.ε_max - d.ε_min)
    _mean_and_excess.(Ref(d.projection), ρ̃, sum(abs2.(v) for v in ∇ρ̃), pixel_radius, a, a′)
end
_density_gradient(d::DesignRegion{N}, ρ̃) where {N} =
    uses_spatial_gradient(d.projection) ? [G * ρ̃ for G in d.G] : [zero(ρ̃) for _ in 1:N]

"""
    surface_average(design, p, average, coefficient) -> [⟨a⟩; T_cc; T_ab...]

The coefficient `a(ε)` of a design in its wave equation: `⟨a⟩` and `T_cc` on every link, then each `T_ab` on every node.
`coefficient` is the pair of functions `(a, da/dε)`. A link that leaves the design takes the mean of its two nodes.
"""
surface_average(d::DesignRegion, p, average, coefficient) =
    _surface_average(d, p, average, coefficient, _surface(d, p, average, coefficient)...)

# The links inside the design and their axes; ∇ρ̃ and `_averages` there and on the nodes
_surface(d::DesignRegion{N}, p, average, coefficient) where {N} =
    _remembered(d.surface, p, (average, coefficient)) do
        links, weights = _design_points(d, average)
        ρ̃ = filtered_density(d, p)
        ∇ρ̃ = _density_gradient(d, ρ̃)
        ∇ρ̃_links = [weights * v for v in ∇ρ̃]
        # the field around the axis of a cylindrical grid comes after those along its links: no surface crosses it
        push!(∇ρ̃_links, zeros(length(links)))
        on_links = _averages(d, weights * ρ̃, ∇ρ̃_links, coefficient, weights * d.pixel_radius)
        on_nodes = _averages(d, ρ̃, ∇ρ̃, coefficient, d.pixel_radius)
        links, weights, _link_axis(d.grid, links), ∇ρ̃, ∇ρ̃_links, on_links, on_nodes
    end

function _surface_average(
    d::DesignRegion{N},
    p,
    average,
    coefficient,
    links,
    _,
    axis,
    ∇ρ̃,
    ∇ρ̃_links,
    on_links,
    on_nodes,
) where {N}
    pairs = _axis_pairs(Val(N))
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
surface_average_vjp(d::DesignRegion, p, average, coefficient, g) =
    _surface_average_vjp(d, p, average, coefficient, g, _surface(d, p, average, coefficient)...)
function _surface_average_vjp(
    d::DesignRegion{N},
    p,
    average,
    coefficient,
    g,
    links,
    weights,
    axis,
    ∇ρ̃,
    ∇ρ̃_links,
    on_links,
    on_nodes,
) where {N}
    pairs, n_links = _axis_pairs(Val(N)), size(average, 1)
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
    gp .+ d.F' * (d.S' * gρ̃)
end

# The nₓ⁴⁻ᵏn_yᵏ, k = 0:4, for a gradient (x, y), and their derivatives in x and y
_quartics(x, y) = (x^4, x^3 * y, x^2 * y^2, x * y^3, y^4)
_quartics_x(x, y) = (4x^3, 3x^2 * y, 2x * y^2, y^3, zero(x))
_quartics_y(x, y) = (zero(x), x^3, 2x^2 * y, 3x * y^2, 4y^3)

"""
    surface_average_elastic(design, p, average, modulus) -> [Eₕ; (⟨E⟩ − Eₕ) nₓ⁴⁻ᵏn_yᵏ for k = 0:4]

The modulus of a design on every cell of `Elasticity2D`: `Eₕ = 1/⟨1/E⟩` and what the
strain along a surface feels on top of it. A cell that leaves the design takes the mean of its four nodes for `Eₕ`.
"""
surface_average_elastic(d::DesignRegion{2}, p, average, modulus) =
    _surface_average_elastic(d, p, average, modulus, _surface_elastic(d, p, average, modulus)...)

# The cells inside the design; ∇ρ̃ and `_averages` there
_surface_elastic(d::DesignRegion{2}, p, average, modulus) =
    _remembered(d.surface, p, (average, modulus)) do
        cells, weights = _design_points(d, average)
        ρ̃ = filtered_density(d, p)
        ∇ρ̃ = [weights * v for v in _density_gradient(d, ρ̃)]
        cells, weights, ∇ρ̃, _averages(d, weights * ρ̃, ∇ρ̃, modulus, weights * d.pixel_radius)
    end

function _surface_average_elastic(d, p, average, modulus, cells, _, ∇ρ̃, on_cells)
    θ = zeros(ComplexF64, size(average, 1), 6)
    θ[:, 1] .= average * modulus[1].(permittivity(d, p))
    for (c, x, y, ((mean, _, _), (t, _, _))) in zip(cells, ∇ρ̃..., on_cells)
        h2 = x^2 + y^2
        θ[c, 1] = mean - h2 * t
        iszero(t) || (θ[c, 2:6] .= t / h2 .* _quartics(x, y))
    end
    vec(θ)
end

"""
    surface_average_elastic_vjp(design, p, average, modulus, g) -> ∂f/∂p

Pull back the derivative `g` of f with respect to `surface_average_elastic(design, p, average, modulus)`.
"""
surface_average_elastic_vjp(d::DesignRegion{2}, p, average, modulus, g) =
    _surface_average_elastic_vjp(d, p, average, modulus, g, _surface_elastic(d, p, average, modulus)...)
function _surface_average_elastic_vjp(d, p, average, modulus, g, cells, weights, ∇ρ̃, on_cells)
    gθ = reshape(g, :, 6)
    # cells that leave the design: through ε on the nodes
    g_outer = gθ[:, 1]
    g_outer[cells] .= 0
    gp = design_vjp(d, p, (transpose(average) * g_outer) .* modulus[2].(permittivity(d, p)))
    # ∂f/∂ρ̃ and ∂f/∂∇ρ̃ on the cells
    gρ̃, gx, gy = zeros(length(cells)), zeros(length(cells)), zeros(length(cells))
    for (i, (c, x, y, ((_, m′, mₕ), (t, t′, tₕ)))) in enumerate(zip(cells, ∇ρ̃..., on_cells))
        h2, g1 = x^2 + y^2, gθ[c, 1]
        gρ̃[i] = real(g1 * (m′ - h2 * t′))
        iszero(t) && continue
        G = view(gθ, c, 2:6)
        along = sum(G .* _quartics(x, y))
        gρ̃[i] += real(along * t′ / h2)
        g_h2 = real(g1 * (mₕ - t - h2 * tₕ) + along * (tₕ - t / h2) / h2)
        gx[i] = 2g_h2 * x + real(sum(G .* _quartics_x(x, y)) * t / h2)
        gy[i] = 2g_h2 * y + real(sum(G .* _quartics_y(x, y)) * t / h2)
    end
    gn = weights' * gρ̃
    uses_spatial_gradient(d.projection) && (gn .+= d.G[1]' * (weights' * gx) .+ d.G[2]' * (weights' * gy))
    gp .+ d.F' * (d.S' * gn)
end
