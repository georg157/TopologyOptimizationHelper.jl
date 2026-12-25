# Design in the stiffness: TE (H_z) polarization  −∇·(ε⁻¹∇)u − ω² u = b

"""
    ScalarWave(grid; ω_pml, coefficient, mass, correct_wave_speed=true)

Scalar wave equation with the material field `ε` in both terms:
`−∇·(a(ε)∇)u − ω² m(ε) u = b`. `coefficient` and `mass` are the pairs of functions `(a, a′)` and `(m, m′)` of one
(complex) node value. Special cases: [`TEHelmholtz`](@ref) (a = 1/ε, m = 1) and [`AcousticHelmholtz`](@ref)
(a = 1/ρ, m = 1/κ); `a = 1, m = ε` is the equation of [`ScalarHelmholtz`](@ref).

`∇u` crosses surfaces, so a design enters through the tensor `⟨a⟩ − T` of `surface_average`. An array `ε` given directly
has no surfaces: each link between two nodes takes the mean of `a` over them.
"""
struct ScalarWave{N, C, M} <: AbstractResonanceProblem
    grid::Grid{N}
    ω_pml::Float64
    average::SparseMatrixCSC{Float64, Int}    # links between nodes × nodes
    coefficient::C
    mass_function::M
    wave_speed_constant::Float64              # c of the wave-speed correction a + c m; 0: uncorrected
    stiffness_map::LinearMatrix                       # K(θ), θ = [a on the links; T_ab on the nodes for each pair of axes]
end

function ScalarWave(g::Grid{N}; ω_pml::Real, coefficient, mass, correct_wave_speed::Bool = true) where {N}
    G, average = _gradient_and_average(g, ω_pml)
    n_links, n = size(G)
    rows, cols, coef, vals = Int[], Int[], Int[], ComplexF64[]
    # K += Σ_k θ[k] (row of A)ᵀ(row of B), the rows of A and B stored as columns
    function add!(A, B, k, column, scale)
        for i in nzrange(A, column), j in nzrange(B, column)
            push!(rows, rowvals(A)[i])
            push!(cols, rowvals(B)[j])
            push!(coef, k)
            push!(vals, scale * nonzeros(A)[i] * nonzeros(B)[j])
        end
    end
    Gt = sparse(transpose(G))
    for link in 1:n_links
        add!(Gt, Gt, link, link, 1)
    end
    # ∂u along each axis at a node: the mean over the two links that meet there
    ends = [0; _last_links(g)]
    n_averaged = vec(sum(!iszero, average; dims = 2))
    at_nodes = map(1:N) do c
        links = (ends[c] + 1):ends[c + 1]
        touches = map(x -> x > 0 ? 0.5 : 0.0, average[links, :])
        # a link across a center (`_join_across`) has two nodes and a factor 1/√2 in G, but averages one node
        across = [length(nzrange(Gt, l)) == 2 && n_averaged[l] == 1 ? √2 : 1.0 for l in links]
        Gt[:, links] * (Diagonal(across) * touches)
    end
    pairs = _axis_pairs(Val(N))
    for (k, (a, b)) in enumerate(pairs), node in 1:n
        add!(at_nodes[a], at_nodes[b], n_links + (k - 1) * n + node, node, -1)
        add!(at_nodes[b], at_nodes[a], n_links + (k - 1) * n + node, node, -1)
    end
    stiffness_map = LinearMatrix(n, rows, cols, coef, vals, n_links + length(pairs) * n)
    c = correct_wave_speed ? _wave_speed_constant(g, ω_pml) : 0.0
    ScalarWave(g, Float64(ω_pml), average, coefficient, mass, c, stiffness_map)
end

parameter_length(p::ScalarWave) = length(p.grid)
system_size(p::ScalarWave) = length(p.grid)
_wave_speed_constant(p::ScalarWave) = p.wave_speed_constant
_linear_stiffness(p::ScalarWave) = p.stiffness_map
_node_stiffness(p::ScalarWave, ε) =
    p.average * (p.coefficient[1].(ε) .+ p.wave_speed_constant .* p.mass_function[1].(ε))
_node_stiffness_vjp(p::ScalarWave, ε, g) =
    (transpose(p.average) * g) .* (p.coefficient[2].(ε) .+ p.wave_speed_constant .* p.mass_function[2].(ε))
_node_mass(p::ScalarWave) = p.mass_function
stiffness(p::ScalarWave, ε) = _assemble(p.stiffness_map, _stiffness_coefficients(p, ε))
stiffness_vjp(p::ScalarWave, ε, a, c) = _linear_stiffness_vjp(p, ε, a, c)
mass(p::ScalarWave, ε) = spdiagm(0 => mass_diagonal(p, ε))
mass_matrix_is_diagonal(::ScalarWave) = true
mass_diagonal(p::ScalarWave, ε) = _mass_on_nodes(p, ε)
mass_vjp(p::ScalarWave, ε, a, c) = _mass_on_nodes_vjp(p, ε, a .* c)

# A `ScalarWave` with a = 1/ε, m = 1.
"""
    TEHelmholtz(grid; ω_pml, correct_wave_speed=true)

Wave equation `−∇·(ε⁻¹∇v) − ω²v = b` for the ``H_z`` polarization in 2D, or for the magnetic field of a layered
stack in 1D. A point source is a magnetic dipole, and its LDOS is the magnetic LDOS.

- `ω_pml`: frequency at which the PML and the wave speed are evaluated, normally the target frequency.
- `correct_wave_speed`: compensate the wave speed on the grid, as in [`ScalarHelmholtz`](@ref).
"""
TEHelmholtz(g::Grid; ω_pml::Real, correct_wave_speed::Bool = true) = ScalarWave(
    g;
    ω_pml,
    correct_wave_speed,
    coefficient = (e -> inv(e), e -> -inv(e)^2),
    mass = (e -> one(e), e -> zero(e)),
)

# A `ScalarWave`. ρ⁻¹ follows the same linear interpolation as κ⁻¹, from 1 to 1/ρ_solid.
"""
    AcousticHelmholtz(grid; ω_pml, ρ_solid, κ_solid, correct_wave_speed=true)

Pressure acoustics, `−∇·(ρ⁻¹∇v) − ω²κ⁻¹v = b` for the pressure `v`, in units where the background fluid has `ρ = κ = 1`. The material
field is the relative compressibility `κ⁻¹`: use `ε_max = 1/κ_solid` in `DesignRegion`. A point source is
a monopole.

- `ω_pml`: frequency at which the PML and the wave speed are evaluated, normally the target frequency.
- `ρ_solid`, `κ_solid`: density and bulk modulus of the solid, relative to the fluid.
- `correct_wave_speed`: compensate the wave speed on the grid, as in [`ScalarHelmholtz`](@ref).
"""
function AcousticHelmholtz(g::Grid; ω_pml::Real, ρ_solid::Real, κ_solid::Real, correct_wave_speed::Bool = true)
    s = (1 / ρ_solid - 1) / (1 / κ_solid - 1)           # dρ⁻¹/dκ⁻¹ along the interpolation
    ScalarWave(
        g;
        ω_pml,
        correct_wave_speed,
        coefficient = (e -> 1 + s * (e - 1), e -> s * one(e)),
        mass = (e -> e, e -> one(e)),
    )
end

_unknowns(physics::Union{ScalarHelmholtz, ScalarWave}) = _points(physics.grid), zeros(Int, length(physics.grid))
