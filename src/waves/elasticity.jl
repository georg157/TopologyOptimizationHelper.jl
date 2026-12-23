# 2D linear elasticity (plane stress) with a complex-coordinate PML: mechanical resonators.
#
#   −∇·σ(u) − ω² ρ u = f,   σ = D(E, ν) ε(u)
#
# Bilinear (Q1) finite elements on the grid's cells, nodes = grid nodes, two displacement
# unknowns per node (interleaved: ux₁, uy₁, ux₂, …). The PML stretches each cell's
# coordinates by s = 1 + iσ(ξ)/ω_pml at its centre: ∂/∂x̃ = s_x⁻¹ ∂/∂x and dx̃dỹ = s_x s_y dxdy.
# The weak form is a bilinear form (no complex conjugates), so K and M are complex symmetric
# (Kᵀ = K, Mᵀ = M), as the single-adjoint formulas require. The material field ε (one value
# per node) sets Young's modulus E(ε) and density ρ(ε) through user-given interpolations;
# each cell uses the mean of its four nodes.

"""
    Elasticity2D(grid; ω_pml, modulus, density, ν=0.3)

Plane-stress elasticity `−∇·σ(u) − ω²ρu = f` on the cells of a 2D `grid`, with PMLs, two
displacement components per node (system size `2length(grid)`) and the material field `ε`
(one value per node). `modulus = (E, E′)` and `density = (ρ, ρ′)` are functions of a node
value and their derivatives; for example, solid where `ε = 1` and a soft "void" elsewhere.
Lumped (diagonal) mass. Both K and M depend on ε and are complex symmetric. The source is a
force vector, e.g. [`point_force`](@ref); its LDOS is the power a time-harmonic point force
injects (the mechanical admittance).
"""
struct Elasticity2D{E, R} <: AbstractResonanceProblem
    grid::Grid{2}
    ω_pml::Float64
    ν::Float64
    modulus::E
    density::R
    cells::Matrix{Int}                         # 4 × ncells node indices (counter-clockwise)
    wcell::Vector{ComplexF64}                   # stretched cell area s_x s_y h_x h_y
    lin::LinearStiffness                        # K = Σ_cells E_c K̂_c (K̂_c: 8 × 8 at E = 1)
end

function Elasticity2D(g::Grid{2}; ω_pml::Real, modulus, density, ν::Real = 0.3)
    nx, ny = g.n
    hx, hy = g.h
    Lx, Ly = g.L .+ 2g.dpml
    node(i, j) = i + (j - 1) * nx
    cells = Matrix{Int}(undef, 4, (nx - 1) * (ny - 1))
    wcell = ComplexF64[]
    rows, cols, coef, vals = Int[], Int[], Int[], ComplexF64[]
    dofs(c) = vec([2n - 2 + d for d in 1:2, n in c])
    D = [1 ν 0; ν 1 0; 0 0 (1 - ν)/2] ./ (1 - ν^2)
    gp = (-1 / sqrt(3), 1 / sqrt(3))
    k = 0
    for j in 1:(ny - 1), i in 1:(nx - 1)
        k += 1
        cells[:, k] .= (node(i, j), node(i + 1, j), node(i + 1, j + 1), node(i, j + 1))
        sx = 1 + im * _pml_sigma((i + 0.5) * hx, Lx, g) / ω_pml
        sy = 1 + im * _pml_sigma((j + 0.5) * hy, Ly, g) / ω_pml
        Ke = zeros(ComplexF64, 8, 8)
        for ξ in gp, η in gp
            # Q1 shape-function derivatives on [-1,1]², mapped to stretched physical coordinates
            dN = [(-(1 - η), -(1 - ξ)), ((1 - η), -(1 + ξ)), ((1 + η), (1 + ξ)), (-(1 + η), (1 - ξ))]
            B = zeros(ComplexF64, 3, 8)
            for a in 1:4
                dx = dN[a][1] / 4 * 2 / hx / sx
                dy = dN[a][2] / 4 * 2 / hy / sy
                B[1, 2a - 1] = dx
                B[2, 2a] = dy
                B[3, 2a - 1] = dy
                B[3, 2a] = dx
            end
            Ke .+= transpose(B) * D * B .* (sx * sy * hx * hy / 4)   # Gauss weight 1, Jacobian hx hy/4
        end
        push!(wcell, sx * sy * hx * hy)
        d = dofs(view(cells, :, k))
        append!(rows, repeat(d, 8))
        append!(cols, repeat(d; inner = 8))
        append!(coef, fill(k, 64))
        append!(vals, vec(Ke))
    end
    lin = LinearStiffness(2length(g), rows, cols, coef, vals, size(cells, 2))
    Elasticity2D(g, Float64(ω_pml), Float64(ν), modulus, density, cells, wcell, lin)
end

parameter_length(p::Elasticity2D) = length(p.grid)
system_size(p::Elasticity2D) = 2length(p.grid)
_cell_mean(p::Elasticity2D, v) = vec(sum(v[p.cells]; dims = 1)) ./ 4

stiffness(p::Elasticity2D, ε) = _assemble(p.lin, _stiffness_coefficients(p, ε))
_linear_stiffness(p::Elasticity2D) = p.lin
_stiffness_coefficients(p::Elasticity2D, ε) = _cell_mean(p, p.modulus[1].(vec(ε)))
# E_c is the mean of E(ε) over the cell's four nodes
function _coefficients_vjp(p::Elasticity2D, ε, gθ)
    g = zeros(ComplexF64, length(p.grid))
    for (k, cell) in enumerate(eachcol(p.cells))
        g[cell] .+= gθ[k] / 4
    end
    g .* p.modulus[2].(vec(ε))
end

mass_matrix_is_diagonal(::Elasticity2D) = true
function mass_diagonal(p::Elasticity2D, ε)
    ρ = _cell_mean(p, p.density[1].(vec(ε)))
    m = zeros(ComplexF64, length(p.grid))
    for (k, c) in enumerate(eachcol(p.cells))
        m[c] .+= ρ[k] * p.wcell[k] / 4
    end
    repeat(m; inner = 2)
end
mass(p::Elasticity2D, ε) = spdiagm(0 => mass_diagonal(p, ε))

stiffness_vjp(p::Elasticity2D, ε, a, c) = _linear_stiffness_vjp(p, ε, a, c)

# aᵀMc = Σ_cells ρ_c (w_c/4) Σ_{n ∈ c} (a·c)_n,  ρ_c = mean of ρ(ε) over the cell's nodes
function mass_vjp(p::Elasticity2D, ε, a, c)
    ac = a[1:2:end] .* c[1:2:end] .+ a[2:2:end] .* c[2:2:end]
    g = zeros(ComplexF64, length(p.grid))
    for (k, cell) in enumerate(eachcol(p.cells))
        g[cell] .+= (p.wcell[k] / 4) * sum(view(ac, cell)) / 4
    end
    g .* p.density[2].(vec(ε))
end

"""
    point_force(grid, x, direction) -> force vector for [`Elasticity2D`](@ref)

A unit point force at the node nearest to `x` along the unit vector `direction`, as a
vector of length `2length(grid)` (interleaved components).
"""
function point_force(g::Grid{2}, x, direction)
    b = zeros(ComplexF64, 2length(g))
    n = LinearIndices(size(g))[nearest_index(g, x)]
    d = collect(Float64, direction) ./ norm(direction)
    b[2n - 1], b[2n] = d
    b
end

_source_nodes(physics::Elasticity2D, b) = abs.(b[1:2:end]) .+ abs.(b[2:2:end])

# Displacements (interleaved ux, uy per node) are polar vectors: a mirror flips the normal
# component, C2 both, and C4 rotates them, (ux, uy) ↦ (−uy, ux) at the image node.
function _orbits(physics::Elasticity2D, sym, χ)
    g = physics.grid
    cart, lin = CartesianIndices(size(g)), LinearIndices(size(g))
    maps = map(zip(sym, χ)) do (s, c)
        function (i)
            node, comp = fld1(i, 2), mod1(i, 2)
            J = lin[_image(s, cart[node], size(g))]
            s === :c4 && return (2J - 2 + (3 - comp), c * (comp == 1 ? 1 : -1))
            flip = s === :c2 || (comp == 1 && s in (:mirror, :mirror_x)) || (comp == 2 && s === :mirror_y)
            (2J - 2 + comp, c * (flip ? -1 : 1))
        end
    end
    signed_orbit_map(system_size(physics), maps)
end
