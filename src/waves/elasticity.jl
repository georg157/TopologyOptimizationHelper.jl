# 2D linear elasticity (plane stress) with a complex-coordinate PML: mechanical resonators.
#
#   −∇·τ(v) − ω² ρ v = b,   τ = D(E, ν) strain(v)
#
# Bilinear (Q1) finite elements on the grid's cells, nodes = grid nodes, two displacement
# unknowns per node (interleaved: ux₁, uy₁, ux₂, …). The PML stretches each cell's
# coordinates by s = 1 + iσ(ξ)/ω_pml at its center: ∂/∂x̃ = s_x⁻¹ ∂/∂x and dx̃dỹ = s_x s_y dxdy.
# The weak form is a bilinear form (no complex conjugates), so K and M are complex symmetric
# (Kᵀ = K, Mᵀ = M), as the single-adjoint formulas require. The material field ε (one value
# per node) sets Young's modulus E(ε) and density ρ(ε) through user-given interpolations:
# E enters on the cells, ρ on the nodes.
#
# Across a surface the traction is continuous, along it the strain. Averaging D over a cell cut by a surface with tangent t
# then gives, for one ν,
#
#     D = Eₕ D̂ + (⟨E⟩ − Eₕ) (t⊗t)(t⊗t),    Eₕ = 1/⟨1/E⟩,  D̂ = D at E = 1:
#
# only a pull along the surface feels the mean modulus. (t⊗t)(t⊗t) is made of the five quartics nₓ⁴, nₓ³n_y, …, n_y⁴.

"""
    Elasticity2D(grid; ω_pml, modulus, density, ν=0.3)

Plane-stress elasticity in 2D, `−∇·τ(v) − ω²ρv = b`, with stress `τ` and two displacement components `v` per node. Its sources are
forces, see [`point_force`](@ref), and its LDOS is the power that a time-harmonic point force injects.

- `ω_pml`: frequency at which the PML is evaluated, normally the target frequency.
- `modulus`, `density`: Young's modulus and density as functions of the material field, each given as a tuple
  `(f, f′)` of the function and its derivative.
- `ν`: Poisson's ratio.
"""
struct Elasticity2D{E, R} <: AbstractResonanceProblem
    grid::Grid{2}
    ω_pml::Float64
    ν::Float64
    modulus::E
    density::R
    average::SparseMatrixCSC{Float64, Int}    # cells × nodes: the mean of a cell's four nodes
    area::Vector{ComplexF64}                  # stretched area of each node, a quarter of its cells
    stiffness_map::LinearMatrix                       # K(θ), θ = [Eₕ on the cells; ⟨E⟩ − Eₕ times each quartic]
end

function Elasticity2D(g::Grid{2}; ω_pml::Real, modulus, density, ν::Real = 0.3)
    _cartesian(g) || throw(ArgumentError("Elasticity2D needs a Cartesian `Grid`"))
    nx, ny = g.n
    hx, hy = g.h
    Lx, Ly = g.L .+ 2g.dpml
    node(i, j) = i + (j - 1) * nx
    cells = Matrix{Int}(undef, 4, (nx - 1) * (ny - 1))
    cell_area = ComplexF64[]
    rows, cols, coef, vals = Int[], Int[], Int[], ComplexF64[]
    dofs(c) = vec([2n - 2 + d for d in 1:2, n in c])
    # stress = D strain, strain = (e_xx, e_yy, 2e_xy): D̂, then the parts of (t⊗t)(t⊗t), t = (−n_y, nₓ)
    Ds = (
        [1 ν 0; ν 1 0; 0 0 (1 - ν)/2] ./ (1 - ν^2),
        [0 0 0; 0 1 0; 0 0 0],
        [0 0 0; 0 0 -1; 0 -1 0],
        [0 1 0; 1 0 0; 0 0 1],
        [0 0 -1; 0 0 0; -1 0 0],
        [1 0 0; 0 0 0; 0 0 0],
    )
    n_cells = size(cells, 2)
    gauss_points = (-1 / sqrt(3), 1 / sqrt(3))
    k = 0
    for j in 1:(ny - 1), i in 1:(nx - 1)
        k += 1
        cells[:, k] .= (node(i, j), node(i + 1, j), node(i + 1, j + 1), node(i, j + 1))
        sx = 1 + im * _pml_sigma((i + 0.5) * hx, Lx, g) / ω_pml
        sy = 1 + im * _pml_sigma((j + 0.5) * hy, Ly, g) / ω_pml
        Kes = [zeros(ComplexF64, 8, 8) for _ in Ds]
        for ξ in gauss_points, η in gauss_points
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
            for (Ke, D) in zip(Kes, Ds)
                Ke .+= transpose(B) * D * B .* (sx * sy * hx * hy / 4)   # Gauss weight 1, Jacobian hx hy/4
            end
        end
        push!(cell_area, sx * sy * hx * hy)
        d = dofs(view(cells, :, k))
        for (q, Ke) in enumerate(Kes)
            append!(rows, repeat(d, 8))
            append!(cols, repeat(d; inner = 8))
            append!(coef, fill((q - 1) * n_cells + k, 64))
            append!(vals, vec(Ke))
        end
    end
    stiffness_map = LinearMatrix(2length(g), rows, cols, coef, vals, length(Ds) * n_cells)
    average = sparse(repeat(1:n_cells; inner = 4), vec(cells), 0.25, n_cells, length(g))
    Elasticity2D(
        g,
        Float64(ω_pml),
        Float64(ν),
        modulus,
        density,
        average,
        transpose(average) * cell_area,
        stiffness_map,
    )
end

parameter_length(p::Elasticity2D) = length(p.grid)
system_size(p::Elasticity2D) = 2length(p.grid)

stiffness(p::Elasticity2D, ε) = _assemble(p.stiffness_map, _stiffness_coefficients(p, ε))
stiffness_vjp(p::Elasticity2D, ε, a, c) = _linear_stiffness_vjp(p, ε, a, c)
_linear_stiffness(p::Elasticity2D) = p.stiffness_map
_node_stiffness(p::Elasticity2D, ε) = p.average * p.modulus[1].(ε)
_node_stiffness_vjp(p::Elasticity2D, ε, g) = (transpose(p.average) * g) .* p.modulus[2].(ε)
_node_mass(p::Elasticity2D) = p.density

mass(p::Elasticity2D, ε) = spdiagm(0 => mass_diagonal(p, ε))
mass_matrix_is_diagonal(::Elasticity2D) = true
mass_diagonal(p::Elasticity2D, ε) = repeat(p.area .* _mass_on_nodes(p, ε); inner = 2)
mass_vjp(p::Elasticity2D, ε, a, c) =
    _mass_on_nodes_vjp(p, ε, p.area .* (a[1:2:end] .* c[1:2:end] .+ a[2:2:end] .* c[2:2:end]))

"""
    point_force(grid, point, direction) -> Vector

Unit point force for [`Elasticity2D`](@ref), at the node nearest to `point` and along the vector `direction`.
"""
function point_force(g::Grid{2}, point, direction)
    b = zeros(ComplexF64, 2length(g))
    n = LinearIndices(size(g))[nearest_index(g, point)]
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
            J = lin[_image(s, cart[node], g)]
            s === :c4 && return (2J - 2 + (3 - comp), c * (comp == 1 ? 1 : -1))
            flip = s === :c2 || (comp == 1 && s in (:mirror, :mirror_x)) || (comp == 2 && s === :mirror_y)
            (2J - 2 + comp, c * (flip ? -1 : 1))
        end
    end
    signed_orbit_map(system_size(physics), maps)
end
