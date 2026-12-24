# A physics with a fixed K and a linear mass restricted to some unknowns: small enough that
# nothing in an optimizer step scales with the grid but the vector ε itself
struct Restricted <: AbstractResonanceProblem
    K::SparseMatrixCSC{ComplexF64, Int}
    M::LinearMatrix      # M(θ), on the same pattern as K
    wave_speed_constant::Float64     # θ = ε(1 − cε)
end
function _restrict(p::AbstractResonanceProblem, keep)
    # K(ε) = Σ θ_f(ε) K_f: keeping some unknowns is a (trivial) symmetry reduction
    mass_matrix_is_diagonal(p) && _linear_stiffness(p) !== nothing && return _keep(p, keep)
    fixed_stiffness(p) || return nothing
    M, B, c = _linear_mass(p), _mass_map(p), _wave_speed_constant(p)
    if M !== nothing        # its θ comes ready from `material`
        K = stiffness(p, nothing)[keep, keep]
        M, c = _reduced_linear_stiffness(M, sparse(1.0I, system_size(p), system_size(p))[:, keep]; also = K), 0.0
    elseif B !== nothing
        K = stiffness(p, nothing)[keep, keep]
        i, j, v = findnz(B[keep, :])
        M = LinearMatrix(length(keep), i, i, j, v, size(B, 2); also = K)
    else
        return nothing
    end
    Restricted(_on_pattern(K, M.pattern), M, c)
end
_keep(p::SymmetryReduced, keep) = SymmetryReduced(p.full, p.P[:, keep])
_keep(p, keep) = SymmetryReduced(p, sparse(1.0I, system_size(p), system_size(p))[:, keep])
parameter_length(p::Restricted) = size(p.M.Φ, 2)
system_size(p::Restricted) = size(p.K, 1)
fixed_stiffness(::Restricted) = true
stiffness(p::Restricted, ε) = p.K
stiffness_vjp(p::Restricted, ε, a, c) = zeros(ComplexF64, length(ε))
_linear_mass(p::Restricted) = p.M
_mass_coefficients(p::Restricted, ε) = _compensated.(vec(ε), p.wave_speed_constant)
_mass_coefficients_vjp(p::Restricted, ε, g) = _compensated_slope.(vec(ε), p.wave_speed_constant) .* g
mass(p::Restricted, ε) = _assemble(p.M, _mass_coefficients(p, ε))
mass_vjp(p::Restricted, ε, a, c) = _bilinear_vjp(p, ε, ((0, 1, a, c),))
