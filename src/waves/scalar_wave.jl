# --------------------------------------------------------------------------------------
# Design in the stiffness: TE (H_z) polarization  −∇·(ε⁻¹∇)u − ω² u = b

# Symmetrized PML first difference along one axis: G = S′^{1/2} D S^{1/2} ((n+1) × n), so
# that −∂ₓ(c ∂ₓ) with link coefficients c is Gᵀ diag(c) G (complex symmetric). Also returns
# the link ← node averaging matrix (a link to the wall sees only its one node).
function _first_difference(g::Grid, axis::Integer, ω_pml::Real)
    n, h = g.n[axis], g.h[axis]
    Ltot = g.L[axis] + 2g.dpml
    o = fill(1 / h, n)
    D = spdiagm(n + 1, n, -1 => -o, 0 => o)
    s(ξ) = inv(1 + im * _pml_sigma(ξ, Ltot, g) / ω_pml)
    x = (1:n) .* h
    x′ = ((0:n) .+ 0.5) .* h
    G = spdiagm(sqrt.(s.(x′))) * D * spdiagm(sqrt.(s.(x)))
    av = spdiagm(n + 1, n, -1 => fill(0.5, n), 0 => fill(0.5, n))
    av[1, 1] = 1.0
    av[n + 1, n] = 1.0
    G, av
end

function _gradient_and_average(g::Grid{N}, ω_pml) where {N}
    # stack the per-axis differences (links of each axis) with x fastest in every block
    blocks = map(1:N) do axis
        G1, a1 = _first_difference(g, axis, ω_pml)
        Is = [sparse(1.0I, n, n) for n in g.n]
        reduce(kron, [a == axis ? G1 : Is[a] for a in N:-1:1]),
        reduce(kron, [a == axis ? sparse(a1) : Is[a] for a in N:-1:1])
    end
    reduce(vcat, first.(blocks)), reduce(vcat, last.(blocks))
end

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
    ends = [0; cumsum([(g.n[c] + 1) * n ÷ g.n[c] for c in 1:N])]
    at_nodes = map(1:N) do c
        links = (ends[c] + 1):ends[c + 1]
        touches = map(x -> x > 0 ? 0.5 : 0.0, average[links, :])
        Gt[:, links] * touches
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

# Signed orbit maps of the unknowns of each physics under grid symmetries with parities χ.
# Scalar node fields: x(image) = χ x.
function _orbits(physics::Union{ScalarHelmholtz, ScalarWave}, sym, χ)
    g = physics.grid
    cart, lin = CartesianIndices(size(g)), LinearIndices(size(g))
    signed_orbit_map(length(g), [i -> (lin[_image(s, cart[i], size(g))], c) for (s, c) in zip(sym, χ)])
end
