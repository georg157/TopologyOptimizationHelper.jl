# --------------------------------------------------------------------------------------
# Design in the stiffness: TE (H_z) polarization  −∇·(ε⁻¹∇)u − ω² u = b

# Symmetrized PML first difference along one axis: G = S′^{1/2} D S^{1/2} ((n+1) × n), so
# that −∂ₓ(c ∂ₓ) with face coefficients c is Gᵀ diag(c) G (complex symmetric). Also returns
# the face ← node averaging matrix (a wall face sees only its one neighbor).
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
    # stack the per-axis differences (faces of each axis) with x fastest in every block
    blocks = map(1:N) do axis
        G1, a1 = _first_difference(g, axis, ω_pml)
        Is = [sparse(1.0I, n, n) for n in g.n]
        reduce(kron, [a == axis ? G1 : Is[a] for a in N:-1:1]),
        reduce(kron, [a == axis ? sparse(a1) : Is[a] for a in N:-1:1])
    end
    reduce(vcat, first.(blocks)), reduce(vcat, last.(blocks))
end

"""
    ScalarWave(grid; ω_pml, coefficient, mass)

Scalar wave equation with the material field `ε` in both terms:
`−∇·(c(ε)∇)u − ω² m(ε) u = b`. `coefficient` and `mass` are `(f, f′)` pairs of functions of
one (complex) node value; `c` is averaged over the two nodes of each cell face. Then
`K(ε) = Gᵀ diag(c̄(ε)) G` with the symmetrized PML difference `G`, and `M = diag(m(ε))`, both
complex symmetric. Special cases: [`TEHelmholtz`](@ref) (c = 1/ε, m = 1) and
[`AcousticHelmholtz`](@ref) (c = 1/ρ, m = 1/κ); `c = 1, m = ε` is the same operator as
[`ScalarHelmholtz`](@ref).
"""
struct ScalarWave{N, C, M} <: AbstractResonanceProblem
    grid::Grid{N}
    ω_pml::Float64
    G::SparseMatrixCSC{ComplexF64, Int}       # faces × nodes
    average::SparseMatrixCSC{Float64, Int}    # faces × nodes
    coefficient::C
    massfun::M
    lin::LinearStiffness                      # K = Σ_f c̄_f G_fᵀG_f
end

function ScalarWave(g::Grid; ω_pml::Real, coefficient, mass)
    G, average = _gradient_and_average(g, ω_pml)
    # K[i, j] += G[f, i] G[f, j] c̄_f for the two nodes of each face
    Gt = sparse(transpose(G))
    rows, cols, coef, vals = Int[], Int[], Int[], ComplexF64[]
    for f in 1:size(Gt, 2), k in nzrange(Gt, f), l in nzrange(Gt, f)
        push!(rows, rowvals(Gt)[k])
        push!(cols, rowvals(Gt)[l])
        push!(coef, f)
        push!(vals, nonzeros(Gt)[k] * nonzeros(Gt)[l])
    end
    lin = LinearStiffness(size(G, 2), rows, cols, coef, vals, size(G, 1))
    ScalarWave(g, Float64(ω_pml), G, average, coefficient, mass, lin)
end

parameter_length(p::ScalarWave) = length(p.grid)
_face_coefficient(p::ScalarWave, ε) = p.average * p.coefficient[1].(vec(ε))
stiffness(p::ScalarWave, ε) = _assemble(p.lin, _face_coefficient(p, ε))
_linear_stiffness(p::ScalarWave) = p.lin
_stiffness_coefficients(p::ScalarWave, ε) = _face_coefficient(p, ε)
# ∂c̄_f/∂ε_k = average[f,k] c′(ε_k)
_coefficients_vjp(p::ScalarWave, ε, gθ) = (transpose(p.average) * gθ) .* p.coefficient[2].(vec(ε))
mass(p::ScalarWave, ε) = spdiagm(0 => mass_diagonal(p, ε))
mass_matrix_is_diagonal(::ScalarWave) = true
mass_diagonal(p::ScalarWave, ε) = ComplexF64.(p.massfun[1].(vec(ε)))
mass_vjp(p::ScalarWave, ε, a, c) = a .* c .* p.massfun[2].(vec(ε))
stiffness_vjp(p::ScalarWave, ε, a, c) = _linear_stiffness_vjp(p, ε, a, c)

# A `ScalarWave`. The design enters the stiffness: on each cell face the coefficient is the mean of 1/ε over its two nodes
# (the effective medium for a field normal to an interface).
"""
    TEHelmholtz(grid; ω_pml)

Wave equation `−∇·(ε⁻¹∇v) − ω²v = b` for the ``H_z`` polarization in 2D, or for the magnetic field of a layered
stack in 1D. A point source is a magnetic dipole, and its LDOS is the magnetic LDOS.

- `ω_pml`: frequency at which the PML is evaluated, normally the target frequency.
"""
TEHelmholtz(g::Grid; ω_pml::Real) =
    ScalarWave(g; ω_pml, coefficient = (e -> inv(e), e -> -inv(e)^2), mass = (e -> one(e), e -> zero(e)))

# A `ScalarWave`. ρ⁻¹ follows the same linear interpolation as κ⁻¹, from 1 to 1/ρ_solid.
"""
    AcousticHelmholtz(grid; ω_pml, ρ_solid, κ_solid)

Pressure acoustics, `−∇·(ρ⁻¹∇v) − ω²κ⁻¹v = b` for the pressure `v`, in units where the background fluid has `ρ = κ = 1`. The material
field is the relative compressibility `κ⁻¹`: use `ε_max = 1/κ_solid` in `DesignRegion`. A point source is
a monopole.

- `ω_pml`: frequency at which the PML is evaluated, normally the target frequency.
- `ρ_solid`, `κ_solid`: density and bulk modulus of the solid, relative to the fluid.
"""
function AcousticHelmholtz(g::Grid; ω_pml::Real, ρ_solid::Real, κ_solid::Real)
    s = (1 / ρ_solid - 1) / (1 / κ_solid - 1)           # dρ⁻¹/dκ⁻¹ along the interpolation
    ScalarWave(g; ω_pml, coefficient = (e -> 1 + s * (e - 1), e -> s * one(e)), mass = (e -> e, e -> one(e)))
end

# Signed orbit maps of the unknowns of each physics under grid symmetries with parities χ.
# Scalar node fields: x(image) = χ x.
function _orbits(physics::Union{ScalarHelmholtz, ScalarWave}, sym, χ)
    g = physics.grid
    cart, lin = CartesianIndices(size(g)), LinearIndices(size(g))
    signed_orbit_map(length(g), [i -> (lin[_image(s, cart[i], size(g))], c) for (s, c) in zip(sym, χ)])
end
