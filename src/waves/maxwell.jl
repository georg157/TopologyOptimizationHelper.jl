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

# The three components of E live on the edges of the node lattice, system size (nx+1)ny nz + nx(ny+1)nz + nx ny(nz+1). ε has
# one value per grid node (`parameter_length = length(grid)`); each edge uses the mean of its two end nodes. PMLs as uniaxial
# material tensors, evaluated at ω_pml, keep K frequency-independent and K, M complex symmetric. The curl-curl operator has
# a large null space (static gradient fields at ω = 0), far from any optical ω, so it does not affect driven solves or
# resonances near ω.
"""
    Maxwell3D(grid; ω_pml, correct_wave_speed=true)

Full-vector Maxwell equations in 3D, `∇×∇×E − ω²ε(x)E = b`, on a Yee grid. Its sources are electric dipoles, see
[`dipole_source`](@ref).

- `ω_pml`: frequency at which the PML and the wave speed are evaluated, normally the target frequency.
- `correct_wave_speed`: compensate the wave speed on the grid, as in [`ScalarHelmholtz`](@ref).

A design's surfaces use the average of `ε` that fits the direction of the field: `⟨ε⟩` along a surface and `1/⟨1/ε⟩`
across it. An array `ε` given directly has no surfaces: each edge takes the mean of its two nodes.
"""
struct Maxwell3D <: AbstractResonanceProblem
    grid::Grid{3}
    ω_pml::Float64
    C::SparseMatrixCSC{Float64, Int}          # curl: H faces × E edges
    μinv::Vector{ComplexF64}                  # UPML 1/Λ on the H faces
    average::SparseMatrixCSC{Float64, Int}    # edges × nodes
    Λ::Vector{ComplexF64}                     # UPML factor of each edge
    wave_speed_constant::Float64              # c of the wave-speed correction ε(1 − cε); 0: uncorrected
    # K = Cᵀdiag(μinv)C and the map of M, formed on first use: a symmetry-reduced
    # problem never keeps them on the full grid (they are several times larger than C)
    cache::Base.RefValue{Union{Nothing, Tuple{SparseMatrixCSC{ComplexF64, Int}, LinearMatrix}}}
end

# 1D pieces along one axis: difference nodes → half nodes ((n+1) × n, Dirichlet walls), the
# half-node ← node average, and the PML stretch s = 1 + iσ/ω_pml on nodes and on half nodes.
function _yee_axis(g::Grid, axis::Integer, ω_pml::Real)
    n, h = g.n[axis], g.h[axis]
    Ltot = g.L[axis] + 2g.dpml
    o = fill(1 / h, n)
    D = spdiagm(n + 1, n, -1 => -o, 0 => o)
    av = spdiagm(n + 1, n, -1 => fill(0.5, n), 0 => fill(0.5, n))
    av[1, 1] = 1.0
    av[n + 1, n] = 1.0
    s(ξ) = 1 + im * _pml_sigma(ξ, Ltot, g) / ω_pml
    (D = D, av = av, node = s.((1:n) .* h), half = s.(((0:n) .+ 0.5) .* h))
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
    average = [
        _kron3(sparse(ax[1].av), Id[2], Id[3])
        _kron3(Id[1], sparse(ax[2].av), Id[3])
        _kron3(Id[1], Id[2], sparse(ax[3].av))
    ]
    cache = Ref{Union{Nothing, Tuple{SparseMatrixCSC{ComplexF64, Int}, LinearMatrix}}}(nothing)
    Maxwell3D(
        g,
        Float64(ω_pml),
        sparse(C),
        μinv,
        average,
        Λe,
        correct_wave_speed ? _wave_speed_constant(g, ω_pml) : 0.0,
        cache,
    )
end

_stiffness_uncached(p::Maxwell3D, ε) = SparseMatrixCSC{ComplexF64, Int}(transpose(p.C) * spdiagm(0 => p.μinv) * p.C)
# (K, M's map) on their common pattern. θ = [ε_edges; T_yz; T_xz; T_xy]
function _matrices_uncached(p::Maxwell3D)
    n, N = system_size(p), length(p.grid)
    rows, cols, coef, vals = collect(1:n), collect(1:n), collect(1:n), copy(p.Λ)
    q = sqrt.(p.Λ)
    nodes = sparse(transpose(p.average))
    edges = zeros(Int, 2, 3, N)                              # the two edges of each component at a node
    last_edge = cumsum([(p.grid.n[c] + 1) * N ÷ p.grid.n[c] for c in 1:3])
    for e in 1:n, k in nzrange(nodes, e)
        I, c = rowvals(nodes)[k], searchsortedfirst(last_edge, e)
        edges[edges[1, c, I] == 0 ? 1 : 2, c, I] = e
    end
    for (k, (a, b)) in enumerate(_axis_pairs(Val(3))), I in 1:N
        for (c, c′) in ((a, b), (b, a)), i in view(edges, :, c, I), j in view(edges, :, c′, I)
            push!(rows, i)
            push!(cols, j)
            push!(coef, n + (k - 1) * N + I)
            push!(vals, -q[i] * q[j] / 4)
        end
    end
    K = _stiffness_uncached(p, nothing)
    M = LinearMatrix(n, rows, cols, coef, vals, n + 3N; also = K)
    _on_pattern(K, M.pattern), M
end
function _matrices(p::Maxwell3D)
    c = p.cache[]
    c === nothing || return c
    p.cache[] = _matrices_uncached(p)
end

parameter_length(p::Maxwell3D) = length(p.grid)
system_size(p::Maxwell3D) = size(p.C, 2)
_wave_speed_constant(p::Maxwell3D) = p.wave_speed_constant
fixed_stiffness(::Maxwell3D) = true
stiffness(p::Maxwell3D, ε) = _matrices(p)[1]
stiffness_vjp(p::Maxwell3D, ε, a, c) = zeros(ComplexF64, length(ε))
_linear_mass(p::Maxwell3D) = _matrices(p)[2]
_on_nodes(p::Maxwell3D, ε) = length(ε) == length(p.grid)
_mass_coefficients(p::Maxwell3D, ε) =
    _on_nodes(p, ε) ? [_compensated.(p.average * vec(ε), p.wave_speed_constant); zeros(3length(p.grid))] : ε
function _mass_coefficients_vjp(p::Maxwell3D, ε, g)
    _on_nodes(p, ε) || return g
    slope = _compensated_slope.(p.average * vec(ε), p.wave_speed_constant)
    transpose(p.average) * (slope .* g[1:system_size(p)])
end
mass(p::Maxwell3D, ε) = _assemble(_linear_mass(p), _mass_coefficients(p, ε))
mass_vjp(p::Maxwell3D, ε, a, c) =
    (L = _linear_mass(p); _mass_coefficients_vjp(p, ε, transpose(L.Φ) * (a[L.I] .* c[L.J])))

# Spread multilinearly over the nearest edges of that component: the weights sum to 1, and a source at the center of a
# symmetric grid stays symmetric.
"""
    dipole_source(physics::Maxwell3D, point, axis) -> Vector

Unit electric point dipole at `point`, polarized along `axis` (1, 2 or 3 for x, y or z). Its LDOS is the
electric LDOS of that polarization.
"""
function dipole_source(prob::Maxwell3D, point, axis::Integer)
    1 <= axis <= 3 || throw(ArgumentError("axis must be 1, 2 or 3"))
    g = prob.grid
    n = g.n
    dims = ntuple(a -> a == axis ? n[a] + 1 : n[a], 3)
    x = Tuple(point)
    length(x) == 3 || throw(DimensionMismatch("point has $(length(x)) coordinates, grid has 3"))
    # position in index units of that component's lattice (half nodes along `axis`)
    t = ntuple(a -> (x[a] + g.dpml) / g.h[a] + (a == axis ? 0.5 : 0.0), 3)
    w = zeros(dims)
    corners = ntuple(3) do a
        u = clamp(t[a], 1, dims[a])
        i0 = min(floor(Int, u), dims[a] - 1)
        f = u - i0
        f = abs(f) < 1e-9 ? 0.0 : abs(f - 1) < 1e-9 ? 1.0 : abs(f - 0.5) < 1e-9 ? 0.5 : f
        ((i0, 1 - f), (i0 + 1, f))
    end
    for c in Iterators.product(corners...)
        v = prod(last, c)
        v == 0 || (w[CartesianIndex(first.(c))] += v)
    end
    offsets = (0, (n[1] + 1) * n[2] * n[3], (n[1] + 1) * n[2] * n[3] + n[1] * (n[2] + 1) * n[3])
    b = zeros(ComplexF64, system_size(prob))
    b[(offsets[axis] + 1):(offsets[axis] + length(w))] .= vec(w)
    b
end

# --------------------------------------------------------------------------------------
# Mirror symmetries of vector fields

const _MIRROR_AXIS = (mirror_x = 1, mirror_y = 2, mirror_z = 3)

"""
    edge_symmetry_map(prob::Maxwell3D, mirrors, parities) -> P (unknowns × orbits, entries ±1)

Orbit map of the E fields that are invariant under the given mirrors (`:mirror_x`,
`:mirror_y`, `:mirror_z`, about the grid's center), each with a parity `+1` or `-1`: under a
mirror normal to axis m the field maps as `E(x) ↦ χ R E(Rx)`, where `R` flips the m-th
coordinate and the m-th component (E is a polar vector) and `χ` is the parity. A z-polarized
dipole at the center is invariant under `:mirror_x` and `:mirror_y` with parity +1 and under
`:mirror_z` with parity −1. Unknowns forced to zero by the symmetry (e.g. E_x on an x-mirror
plane with parity +1) belong to no orbit. For `SymmetryReduced`.
"""
function edge_symmetry_map(prob::Maxwell3D, mirrors, parities)
    length(mirrors) == length(parities) || throw(DimensionMismatch("one parity per mirror"))
    n = prob.grid.n
    dims = ntuple(c -> ntuple(a -> a == c ? n[a] + 1 : n[a], 3), 3)
    offsets = cumsum((0, prod(dims[1]), prod(dims[2])))
    N = system_size(prob)
    comp = zeros(Int, N)
    cart = Vector{CartesianIndex{3}}(undef, N)
    for c in 1:3, (k, I) in enumerate(CartesianIndices(dims[c]))
        comp[offsets[c] + k] = c
        cart[offsets[c] + k] = I
    end
    lin = ntuple(c -> LinearIndices(dims[c]), 3)
    maps = map(zip(mirrors, parities)) do (m, χ)
        haskey(_MIRROR_AXIS, m) ||
            throw(ArgumentError("Maxwell3D supports the mirrors :mirror_x, :mirror_y, :mirror_z; got :$m"))
        abs(χ) == 1 || throw(ArgumentError("parities must be ±1"))
        a = _MIRROR_AXIS[m]
        function (i)
            c, I = comp[i], cart[i]
            J = CartesianIndex(ntuple(d -> d == a ? dims[c][a] + 1 - I[d] : I[d], 3))
            offsets[c] + lin[c][J], χ * (c == a ? -1 : 1)     # E is a polar vector
        end
    end
    signed_orbit_map(N, maps)
end

_source_nodes(physics::Maxwell3D, b) = transpose(physics.average) * abs.(b)

_orbits(physics::Maxwell3D, sym, χ) = edge_symmetry_map(physics, sym, χ)
