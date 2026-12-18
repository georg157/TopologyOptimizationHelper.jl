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
# construction. The material field ε lives on the grid's nodes, as in the scalar physics,
# so DesignRegion and every optimizer apply unchanged; each edge sees the mean of its two
# nodes (the effective permittivity for a field parallel to an interface).

"""
    Maxwell3D(grid; ω_pml)

Full-vector Maxwell equations `∇×∇×E − ω²ε(x)E = b` in 3D (c = 1, ω = 2π/λ) on a Yee grid:
the three components of `E` on the edges of the node lattice, system size
`(nx+1)ny nz + nx(ny+1)nz + nx ny(nz+1)`. The material field `ε` has one value per grid node
(`parameter_length = length(grid)`); each edge uses the mean of its two end nodes. PMLs as
uniaxial material tensors, evaluated at `ω_pml`, keep K frequency-independent and K, M
complex symmetric. Sources: [`dipole_source`](@ref). The curl-curl operator has a large
null space (static gradient fields at ω = 0), far from any optical ω, so it does not affect
driven solves or resonances near ω.
"""
struct Maxwell3D <: AbstractResonanceProblem
    grid::Grid{3}
    ω_pml::Float64
    K::SparseMatrixCSC{ComplexF64, Int}
    average::SparseMatrixCSC{Float64, Int}    # edges × nodes
    Λ::Vector{ComplexF64}                     # UPML factor of each edge
    diag_idx::Vector{Int}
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

function Maxwell3D(g::Grid{3}; ω_pml::Real)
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
    K = SparseMatrixCSC{ComplexF64, Int}(transpose(C) * spdiagm(0 => μinv) * C)
    average = [
        _kron3(sparse(ax[1].av), Id[2], Id[3])
        _kron3(Id[1], sparse(ax[2].av), Id[3])
        _kron3(Id[1], Id[2], sparse(ax[3].av))
    ]
    Maxwell3D(g, Float64(ω_pml), K, average, Λe, _diagonal_positions(K))
end

parameter_length(p::Maxwell3D) = length(p.grid)
system_size(p::Maxwell3D) = size(p.K, 1)
stiffness(p::Maxwell3D, ε) = p.K
mass_matrix_is_diagonal(::Maxwell3D) = true
mass_diagonal(p::Maxwell3D, ε) = p.Λ .* (p.average * vec(ε))
mass(p::Maxwell3D, ε) = spdiagm(0 => mass_diagonal(p, ε))
stiffness_vjp(p::Maxwell3D, ε, a, c) = zeros(ComplexF64, length(ε))
# aᵀMc = Σ_e Λ_e a_e c_e Σ_n average[e,n] ε_n
mass_vjp(p::Maxwell3D, ε, a, c) = transpose(p.average) * (p.Λ .* a .* c)

function system_matrix(p::Maxwell3D, ε, ω)
    A = copy(p.K)
    m = mass_diagonal(p, ε)
    @inbounds for (k, j) in enumerate(p.diag_idx)
        A.nzval[j] -= ω^2 * m[k]
    end
    A
end

"""
    dipole_source(prob::Maxwell3D, x, axis) -> source vector

A unit electric point dipole at `x` (a tuple of coordinates, as for [`point_source`](@ref))
polarized along `axis` (1, 2 or 3): spread multilinearly over the nearest edges of that
component, so its weights sum to 1 and a source at the centre of a symmetric grid stays
symmetric. Its LDOS is the electric LDOS of that polarization.
"""
function dipole_source(prob::Maxwell3D, x, axis::Integer)
    1 <= axis <= 3 || throw(ArgumentError("axis must be 1, 2 or 3"))
    g = prob.grid
    n = g.n
    dims = ntuple(a -> a == axis ? n[a] + 1 : n[a], 3)
    x = Tuple(x)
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
`:mirror_y`, `:mirror_z`, about the grid's centre), each with a parity `+1` or `-1`: under a
mirror normal to axis m the field maps as `E(x) ↦ χ R E(Rx)`, where `R` flips the m-th
coordinate and the m-th component (E is a polar vector) and `χ` is the parity. A z-polarized
dipole at the centre is invariant under `:mirror_x` and `:mirror_y` with parity +1 and under
`:mirror_z` with parity −1. Unknowns forced to zero by the symmetry (e.g. E_x on an x-mirror
plane with parity +1) belong to no orbit. For [`SymmetryReduced`](@ref).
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
    # union–find with the sign of each unknown relative to its parent
    parent, sgn, zero_ = collect(1:N), ones(Int, N), falses(N)
    function find(i)
        s = 1
        while parent[i] != i
            s *= sgn[i]
            i = parent[i]
        end
        i, s
    end
    for (m, χ) in zip(mirrors, parities)
        haskey(_MIRROR_AXIS, m) ||
            throw(ArgumentError("Maxwell3D supports the mirrors :mirror_x, :mirror_y, :mirror_z; got :$m"))
        abs(χ) == 1 || throw(ArgumentError("parities must be ±1"))
        a = _MIRROR_AXIS[m]
        for i in 1:N
            c, I = comp[i], cart[i]
            J = CartesianIndex(ntuple(d -> d == a ? dims[c][a] + 1 - I[d] : I[d], 3))
            j = offsets[c] + lin[c][J]
            s = χ * (c == a ? -1 : 1)                     # x_j = s x_i
            (ri, si), (rj, sj) = find(i), find(j)
            if ri == rj
                si * s != sj && (zero_[ri] = true)        # x = −x: the orbit vanishes
            else
                lo, hi = min(ri, rj), max(ri, rj)
                # x_j = s x_i, x_i = si x_ri, x_j = sj x_rj  ⇒  x_rj = si s sj x_ri
                parent[hi] = lo
                sgn[hi] = si * s * sj
                zero_[lo] |= zero_[hi]
            end
        end
    end
    roots = [find(i) for i in 1:N]
    col = zeros(Int, N)
    norb = 0
    for i in 1:N
        if roots[i][1] == i && !zero_[i]
            norb += 1
            col[i] = norb
        end
    end
    rows = [i for i in 1:N if col[roots[i][1]] > 0]
    sparse(rows, [col[roots[i][1]] for i in rows], Float64[roots[i][2] for i in rows], N, norb)
end
