# Full-vector 3D Maxwell on a Yee grid with a uniaxial PML: 3D photonic cavities.
#
#   ∇ × ∇ × E − ω² ε E = b        (c = μ₀ = 1, e^{-iωt};  b = iωJ up to normalization)
#
# Unknowns: the three E components on the edges of the grid's node lattice (E_x at
# (i+½, j, k), etc.), with PEC walls one spacing beyond the outermost nodes, behind the PML.
# The PML is the stretched-coordinate one (∂_w → s_w⁻¹∂_w, s_w = 1 + iσ(w)/ω_pml) written
# as anisotropic material tensors (UPML), ε̃ = εΛ and μ̃ = Λ with Λ = diag(s_y s_z/s_x,
# s_x s_z/s_y, s_x s_y/s_z), so that
#
#   K = Cᵀ diag(μ̃⁻¹) C,    M(ε) = diag(Λ ⋅ ε_edge),
#
# with C the plain (unstretched) Yee curl from edges to faces: both complex symmetric by
# construction.
#
# The material `ε` comes in two forms:
# - one value per grid node, as in the scalar physics. Each edge uses the mean of its two nodes.
# - [ε_edges; T_yz; T_xz; T_xy], the permittivity tensor ⟨ε⟩ − T of `surface_average`: its diagonal on the edges and the rest
#   on the nodes. M = √Λ (diag(ε_edges) − Σ_{a≠b} R_aᵀ diag(T_ab) R_b) √Λ, where R_a averages the two edges of
#   component a at a node. The edges T couples are coupled by K already. `CavityProblem` uses this form.

# The curl-curl operator has a large null space (static gradient fields at ω = 0), far from any optical ω, so it does not affect driven solves or
# resonances near ω.
const _MaxwellMatrices = Union{Nothing, Tuple{SparseMatrixCSC{ComplexF64, Int}, LinearMatrix}}

"""
    Maxwell3D(grid; ω_pml, correct_wave_speed=true)

Full-vector Maxwell equations in 3D, `∇×∇×E − ω²ε(x)E = b`, on a Yee grid. Its sources are electric dipoles, see
[`dipole_source`](@ref).

- `ω_pml`: frequency at which the PML and the wave speed are evaluated, normally the target frequency.
- `correct_wave_speed`: compensate the wave speed on the grid, as in [`ScalarHelmholtz`](@ref).

A design's surfaces use the average of `ε` that fits the direction of the field: `⟨ε⟩` along a surface and `1/⟨1/ε⟩`
across it. An array `ε` given directly has no surfaces: each edge takes the mean of its two nodes.
"""
struct Maxwell3D{N} <: AbstractResonanceProblem
    grid::Grid{N}                             # N = 3, or 2 for a CylindricalGrid (maxwell_cylindrical.jl)
    ω_pml::Float64
    curl::SparseMatrixCSC{Float64, Int}       # curl: H faces × E edges
    μinv::Vector{ComplexF64}                  # UPML 1/Λ on the H faces
    average::SparseMatrixCSC{Float64, Int}    # edges × nodes
    Λ::Vector{ComplexF64}                     # UPML factor of each edge
    wave_speed_constant::Float64              # c of the wave-speed correction ε(1 − cε); 0: uncorrected
    # K = Cᵀdiag(μinv)C and the map of M, formed on first use: a symmetry-reduced
    # problem never keeps them on the full grid (they are several times larger than C)
    cache::Base.RefValue{_MaxwellMatrices}
end

# 1D pieces along one axis: difference nodes → half nodes ((n+1) × n, Dirichlet walls), the
# half-node ← node average, and the PML stretch s = 1 + iσ/ω_pml on nodes and on half nodes.
function _yee_axis(g::Grid, axis::Integer, ω_pml::Real)
    n = g.n[axis]
    D = _difference(g, axis)
    s(ξ) = 1 + im * _pml_sigma(ξ, g, axis) / ω_pml
    (D = D, av = _link_average(n), node = s.(_from_wall(g, axis, 1:n)), half = s.(_from_wall(g, axis, (0:n) .+ 0.5)))
end

# f(s, c) for each component c of E (`along` = 0.5: on the links along c) or of the curl (0: half a step along the other axes),
# with the lengths s of a unit step there
function _on_links(g::Grid{3}, ω_pml, f, along)
    at(c) = Iterators.product(ntuple(a -> (a == c) == (along == 0.5) ? (0:g.n[a]) .+ 0.5 : (1:g.n[a]) .+ 0.0, 3)...)
    reduce(vcat, [vec([f(g.scales(ntuple(a -> _stretched(g, a, i[a], ω_pml)[1], 3)), c) for i in at(c)]) for c in 1:3])
end

# kron with x fastest: factors given as (x, y, z)
_kron3(x, y, z) = kron(z, kron(y, x))
# outer product of three vectors, x fastest
_outer3(x, y, z) = vec(x .* reshape(y, 1, :) .* reshape(z, 1, 1, :))

function Maxwell3D(g::Grid{3}; ω_pml::Real, correct_wave_speed::Bool = true)
    ax = ntuple(a -> _yee_axis(g, a, ω_pml), 3)
    Id = ntuple(a -> sparse(1.0I, g.n[a], g.n[a]), 3)            # on nodes
    Ih = ntuple(a -> sparse(1.0I, g.n[a] + 1, g.n[a] + 1), 3)    # on half nodes
    # ∂_w from an E component to an H component (the other two axes carry over)
    # E_x (h,n,n), E_y (n,h,n), E_z (n,n,h);  H_x (n,h,h), H_y (h,n,h), H_z (h,h,n)
    Dy_Ez = _kron3(Id[1], ax[2].D, Ih[3])     # E_z → H_x
    Dz_Ey = _kron3(Id[1], Ih[2], ax[3].D)     # E_y → H_x
    Dz_Ex = _kron3(Ih[1], Id[2], ax[3].D)     # E_x → H_y
    Dx_Ez = _kron3(ax[1].D, Id[2], Ih[3])     # E_z → H_y
    Dx_Ey = _kron3(ax[1].D, Ih[2], Id[3])     # E_y → H_z
    Dy_Ex = _kron3(Ih[1], ax[2].D, Id[3])     # E_x → H_z
    Z(a, b) = spzeros(size(a, 1), size(b, 2))
    C = [
        Z(Dz_Ey, Dz_Ex) -Dz_Ey Dy_Ez
        Dz_Ex Z(Dz_Ex, Dz_Ey) -Dx_Ez
        -Dy_Ex Dx_Ey Z(Dx_Ey, Dx_Ez)
    ]
    # UPML factors: Λ_ww = Π_{v≠w} s_v / s_w at each point
    sx, sy, sz = ax[1], ax[2], ax[3]
    Λe = [
        _outer3(1 ./ sx.half, sy.node, sz.node)          # E_x at (half, node, node)
        _outer3(sx.node, 1 ./ sy.half, sz.node)          # E_y
        _outer3(sx.node, sy.node, 1 ./ sz.half)          # E_z
    ]
    μinv = [
        _outer3(sx.node, 1 ./ sy.half, 1 ./ sz.half)     # 1/Λ_xx at H_x (node, half, half)
        _outer3(1 ./ sx.half, sy.node, 1 ./ sz.half)     # 1/Λ_yy at H_y
        _outer3(1 ./ sx.half, 1 ./ sy.half, sz.node)     # 1/Λ_zz at H_z
    ]
    if !_cartesian(g)            # lengths s of a unit step: V/s_c² for ε and s_c²/V for the curl, V = Πs; unknowns are s_c E_c
        all(==(:pml), g.edges) || throw(ArgumentError("Maxwell3D needs :pml at every edge in coordinates of your own"))
        _check_pml(g, ω_pml)
        Λe .*= _on_links(g, ω_pml, (s, c) -> prod(s) / s[c]^2, 0.5)
        μinv .*= _on_links(g, ω_pml, (s, c) -> s[c]^2 / prod(s), 0.0)
    end
    average = [
        _kron3(sparse(ax[1].av), Id[2], Id[3])
        _kron3(Id[1], sparse(ax[2].av), Id[3])
        _kron3(Id[1], Id[2], sparse(ax[3].av))
    ]
    Maxwell3D{3}(
        g,
        Float64(ω_pml),
        sparse(C),
        μinv,
        average,
        Λe,
        correct_wave_speed ? _wave_speed_constant(g, ω_pml) : 0.0,
        Ref{_MaxwellMatrices}(nothing),
    )
end

_stiffness_uncached(p::Maxwell3D, ε) =
    SparseMatrixCSC{ComplexF64, Int}(transpose(p.curl) * spdiagm(0 => p.μinv) * p.curl)
# (K, M's map) on their common pattern. θ = [ε_edges; T_yz; T_xz; T_xy], or [ε_edges; T_rz] on a cylindrical grid
_n_tensor_entries(p::Maxwell3D{N}) where {N} = length(_axis_pairs(Val(N))) * length(p.grid)
function _matrices_uncached(p::Maxwell3D{D}) where {D}
    n, N = system_size(p), length(p.grid)
    rows, cols, coef, vals = collect(1:n), collect(1:n), collect(1:n), copy(p.Λ)
    q = sqrt.(p.Λ)
    nodes = sparse(transpose(p.average))
    edges = zeros(Int, 2, 3, N)                              # the two edges of each component at a node
    last_edge = _last_links(p.grid)
    for e in 1:n, k in nzrange(nodes, e)
        I, c = rowvals(nodes)[k], searchsortedfirst(last_edge, e)
        edges[edges[1, c, I] == 0 ? 1 : 2, c, I] = e
    end
    for (k, (a, b)) in enumerate(_axis_pairs(Val(D))), I in 1:N
        for (c, c′) in ((a, b), (b, a)), i in view(edges, :, c, I), j in view(edges, :, c′, I)
            push!(rows, i)
            push!(cols, j)
            push!(coef, n + (k - 1) * N + I)
            push!(vals, -q[i] * q[j] / 4)
        end
    end
    K = _stiffness_uncached(p, nothing)
    M = LinearMatrix(n, rows, cols, coef, vals, n + _n_tensor_entries(p); also = K)
    _on_pattern(K, M.pattern), M
end
function _matrices(p::Maxwell3D)
    c = p.cache[]
    c === nothing || return c
    p.cache[] = _matrices_uncached(p)
end

parameter_length(p::Maxwell3D) = length(p.grid)
system_size(p::Maxwell3D) = size(p.curl, 2)
_wave_speed_constant(p::Maxwell3D) = p.wave_speed_constant
fixed_stiffness(::Maxwell3D) = true
stiffness(p::Maxwell3D, ε) = _matrices(p)[1]
stiffness_vjp(p::Maxwell3D, ε, a, c) = zeros(ComplexF64, length(ε))
_linear_mass(p::Maxwell3D) = _matrices(p)[2]
_mass_coefficients(p::Maxwell3D, ε) =
    _on_nodes(p, ε) ? [_compensated.(p.average * vec(ε), p.wave_speed_constant); zeros(_n_tensor_entries(p))] : ε
function _mass_coefficients_vjp(p::Maxwell3D, ε, g)
    _on_nodes(p, ε) || return g
    slope = _compensated_slope.(p.average * vec(ε), p.wave_speed_constant)
    transpose(p.average) * (slope .* g[1:system_size(p)])
end
mass(p::Maxwell3D, ε) = _assemble(_linear_mass(p), _mass_coefficients(p, ε))
mass_vjp(p::Maxwell3D, ε, a, c) =
    (L = _linear_mass(p); _mass_coefficients_vjp(p, ε, transpose(L.Φ) * (a[L.I] .* c[L.J])))

# The two of n points next to the position t, counted in points, and the part of a source each gets
function _shares(t, n)
    u = clamp(t, 1, n)
    i0 = min(floor(Int, u), n - 1)
    f = u - i0
    f = abs(f) < 1e-9 ? 0.0 : abs(f - 1) < 1e-9 ? 1.0 : abs(f - 0.5) < 1e-9 ? 0.5 : f
    ((i0, 1 - f), (i0 + 1, f))
end

# Spread multilinearly over the nearest edges of that component: the weights sum to 1, and a source at the center of a
# symmetric grid stays symmetric.
"""
    dipole_source(physics::Maxwell3D, point, axis) -> Vector

Unit electric point dipole at `point`, polarized along `axis` (1, 2 or 3 for x, y or z). Its LDOS is the
electric LDOS of that polarization.
"""
function dipole_source(prob::Maxwell3D{3}, point, axis::Integer)
    1 <= axis <= 3 || throw(ArgumentError("axis must be 1, 2 or 3"))
    g = prob.grid
    n = g.n
    dims = ntuple(a -> a == axis ? n[a] + 1 : n[a], 3)
    x = Tuple(point)
    length(x) == 3 || throw(DimensionMismatch("point has $(length(x)) coordinates, grid has 3"))
    # position in index units of that component's lattice (half nodes along `axis`)
    t = ntuple(a -> _node_number(g, a, x[a]; links = a == axis), 3)
    w = zeros(dims)
    corners = ntuple(3) do a
        _shares(t[a], dims[a])
    end
    for c in Iterators.product(corners...)
        v = prod(last, c)
        v == 0 || (w[CartesianIndex(first.(c))] += v)
    end
    if !_even(g)                 # unknowns are √V E, as in `_per_volume!`; V is the volume around an edge
        width(a, i) = a == axis ? _link_length(g, a, i - 1) : _cell_width(g, a, i)
        w ./= [sqrt(prod(width(a, I[a]) / g.h[a] for a in 1:3)) for I in CartesianIndices(w)]
    end
    if !_cartesian(g)            # unknowns are s E, s the length of a step
        w ./= [
            real(g.scales(ntuple(a -> _from_wall(g, a, I[a] - (a == axis) / 2) - g.pml[a], 3))[axis]) for
            I in CartesianIndices(w)
        ]
    end
    offsets = (0, (n[1] + 1) * n[2] * n[3], (n[1] + 1) * n[2] * n[3] + n[1] * (n[2] + 1) * n[3])
    b = zeros(ComplexF64, system_size(prob))
    b[(offsets[axis] + 1):(offsets[axis] + length(w))] .= vec(w)
    b
end

# E along axis c sits on the links along c, halfway between two nodes
function _unknowns(physics::Maxwell3D{3})
    g = physics.grid
    _cartesian(g) || return nothing              # components along curved axes: solved on the whole grid
    along(a, c) = _from_wall(g, a, (1:(g.n[a] + (a == c))) .- (a == c) / 2) .- _from_wall(g, a, (g.n[a] + 1) / 2)
    points = [vec(collect(Iterators.product(ntuple(a -> along(a, c), 3)...))) for c in 1:3]
    reduce(vcat, points), reduce(vcat, fill.(1:3, length.(points)))
end

_source_nodes(physics::Maxwell3D, b) = transpose(physics.average) * abs.(b)
