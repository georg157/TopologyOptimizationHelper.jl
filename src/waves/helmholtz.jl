# Scalar waves with the design in the mass: E_z in 2D (TM) and 1D optics.

# A fixed ω_pml keeps K frequency-independent, so the resonance problem is a linear generalized eigenproblem
# K u = ω₀² M(ε) u.
#
# M(ε) = diag(ε(1 − cε)), not diag(ε): on the grid a wave of wavenumber k = ω√ε along the unit vector n sees
# −∇² as Σₐ (2/hₐ)² sin²(kₐhₐ/2) ≈ k² − Σₐ hₐ²kₐ⁴/12, so with M = ε it is too slow. c = ω²/12 ⋅ Σₐ hₐ²⟨nₐ⁴⟩, averaged over the
# directions n, restores the speed at ω = ω_pml. On slabs and cylinders with ε = 12 it cuts the LDOS error 4–10×.
"""
    ScalarHelmholtz(grid; ω_pml, correct_wave_speed=true)

Scalar wave equation `−∇²v − ω²εv = b`: the ``E_z`` polarization in 2D, normal incidence on a layered stack
in 1D, scalar waves in 3D.

- `ω_pml`: frequency at which the PML and the wave speed are evaluated, normally the target frequency.
- `correct_wave_speed`: waves on the grid are too slow, by about (ω√ε h)²/24. `true` compensates by using
  `ε(1 − cε)`, `c ∝ (ωh)²`, in place of `ε`. `false` gives the plain equations of the published code. No effect on a [`PolarGrid`](@ref).
"""
struct ScalarHelmholtz{N} <: AbstractResonanceProblem
    grid::Grid{N}
    ω_pml::Float64
    K::SparseMatrixCSC{ComplexF64, Int}
    diag_idx::Vector{Int}     # positions of the diagonal entries in K.nzval
    wave_speed_constant::Float64       # c of the wave-speed correction M = ε(1 − cε)
end

# ⟨nₐ⁴⟩ over directions is 1, 3/8 and 1/5 in 1D, 2D and 3D. On a radial grid all waves go along r, as in 1D, and on a
# cylindrical grid along r and z, as in 2D. On a polar grid the cells change with r and a mode's waves have a preferred direction
# there: the average made the modes of a disc 2–7× worse, so there is none where the length of a step changes.
_wave_speed_constant(g::Grid{N}, ω) where {N} =
    _coordinate_steps(g) ? ω^2 / 12 * sum(abs2, g.h) * (1.0, 3 / 8, 1 / 5)[N] : 0.0
_wave_speed_constant(p::ScalarHelmholtz) = p.wave_speed_constant

function ScalarHelmholtz(g::Grid; ω_pml::Real, correct_wave_speed::Bool = true)
    K = laplacian(g, ω_pml)
    ScalarHelmholtz(
        g,
        Float64(ω_pml),
        K,
        _diagonal_positions(K),
        correct_wave_speed ? _wave_speed_constant(g, ω_pml) : 0.0,
    )
end

parameter_length(p::ScalarHelmholtz) = length(p.grid)
stiffness(p::ScalarHelmholtz, ε) = p.K
mass(p::ScalarHelmholtz, ε) = spdiagm(0 => mass_diagonal(p, ε))
stiffness_vjp(p::ScalarHelmholtz, ε, a, c) = zeros(ComplexF64, length(ε))
mass_vjp(p::ScalarHelmholtz, ε, a, c) = _compensated_slope.(vec(ε), p.wave_speed_constant) .* a .* c

# A = K - ω² M(ε) built by writing into a copy of K's nonzeros: keeps the sparsity
# pattern identical between iterations (needed for symbolic-factorization reuse).
function system_matrix(p::ScalarHelmholtz, ε, ω)
    length(ε) == length(p.grid) ||
        throw(DimensionMismatch("ε has $(length(ε)) values, the grid has $(length(p.grid)) nodes"))
    A = copy(p.K)
    @inbounds for (k, j) in enumerate(p.diag_idx)
        A.nzval[j] -= ω^2 * _compensated(ε[k], p.wave_speed_constant)
    end
    A
end
mass_matrix_is_diagonal(::ScalarHelmholtz) = true
mass_diagonal(p::ScalarHelmholtz, ε) = _compensated.(vec(ε), p.wave_speed_constant)

fixed_stiffness(::ScalarHelmholtz) = true

_mass_map(p::ScalarHelmholtz) = sparse(1.0I, length(p.grid), length(p.grid))
