# A physics with a fixed K and a linear mass restricted to some unknowns: small enough that
# nothing in an optimizer step scales with the grid but the vector ε itself
struct Restricted <: AbstractResonanceProblem
    K::SparseMatrixCSC{ComplexF64, Int}
    B::SparseMatrixCSC{ComplexF64, Int}
    dispersion::Float64     # M = diag(B ε(1 − cε))
end
function _restrict(p::AbstractResonanceProblem, keep)
    # K(ε) = Σ θ_f(ε) K_f: keeping some unknowns is a (trivial) symmetry reduction
    mass_matrix_is_diagonal(p) && _linear_stiffness(p) !== nothing && return _keep(p, keep)
    B = fixed_stiffness(p) ? _mass_map(p) : nothing
    B === nothing && return nothing
    Restricted(stiffness(p, ones(ComplexF64, parameter_length(p)))[keep, keep], B[keep, :], _dispersion(p))
end
_keep(p::SymmetryReduced, keep) = SymmetryReduced(p.full, p.P[:, keep])
_keep(p, keep) = SymmetryReduced(p, sparse(1.0I, system_size(p), system_size(p))[:, keep])
parameter_length(p::Restricted) = size(p.B, 2)
system_size(p::Restricted) = size(p.K, 1)
fixed_stiffness(::Restricted) = true
stiffness(p::Restricted, ε) = p.K
mass_matrix_is_diagonal(::Restricted) = true
mass_diagonal(p::Restricted, ε) = p.B * _corrected.(vec(ε), p.dispersion)
mass(p::Restricted, ε) = spdiagm(0 => mass_diagonal(p, ε))
stiffness_vjp(p::Restricted, ε, a, c) = zeros(ComplexF64, length(ε))
mass_vjp(p::Restricted, ε, a, c) = _corrected_slope.(vec(ε), p.dispersion) .* (transpose(p.B) * (a .* c))
