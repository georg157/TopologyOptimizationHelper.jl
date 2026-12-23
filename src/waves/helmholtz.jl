# Scalar waves with the design in the mass: E_z in 2D (TM) and 1D optics.

"""
    ScalarHelmholtz(grid; ω_pml)

Scalar wave equation `−∇²u − ω²ε(x)u = b` (units with c = 1, so ω = 2π/λ). This is the
E_z (TM) polarization in 2D and normal incidence on a layered stack in 1D.

The PML stretch is evaluated at the fixed frequency `ω_pml` (normally the design
frequency). This keeps K frequency-independent, so the resonance problem is a *linear*
generalized eigenproblem `K u = ω₀² diag(ε) u`.
"""
struct ScalarHelmholtz{N} <: AbstractResonanceProblem
    grid::Grid{N}
    ω_pml::Float64
    K::SparseMatrixCSC{ComplexF64, Int}
    diag_idx::Vector{Int}     # positions of the diagonal entries in K.nzval
end

function ScalarHelmholtz(g::Grid; ω_pml::Real)
    K = laplacian(g, ω_pml)
    ScalarHelmholtz(g, Float64(ω_pml), K, _diagonal_positions(K))
end

parameter_length(p::ScalarHelmholtz) = length(p.grid)
stiffness(p::ScalarHelmholtz, ε) = p.K
mass(p::ScalarHelmholtz, ε) = spdiagm(0 => vec(ε))
stiffness_vjp(p::ScalarHelmholtz, ε, a, c) = zeros(ComplexF64, length(ε))
mass_vjp(p::ScalarHelmholtz, ε, a, c) = a .* c

# A = K - ω² diag(ε) built by writing into a copy of K's nonzeros: keeps the sparsity
# pattern identical between iterations (needed for symbolic-factorization reuse).
function system_matrix(p::ScalarHelmholtz, ε, ω)
    A = copy(p.K)
    @inbounds for (k, j) in enumerate(p.diag_idx)
        A.nzval[j] -= ω^2 * ε[k]
    end
    A
end
mass_matrix_is_diagonal(::ScalarHelmholtz) = true
mass_diagonal(p::ScalarHelmholtz, ε) = vec(ε)

fixed_stiffness(::ScalarHelmholtz) = true

_mass_map(p::ScalarHelmholtz) = sparse(1.0I, length(p.grid), length(p.grid))
