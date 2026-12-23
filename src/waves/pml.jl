# The PML-stretched Laplacian and its pieces, in 1D, 2D and 3D.

# σ(ξ) = σ₀ ξ² over a layer of depth d, with σ₀ chosen so that the round-trip power
# reflection at normal incidence is R:  exp(-4 ∫σ/c) = R  ⇒  σ₀ = -3 ln R / (4 d³).
pml_strength(g::Grid) = -3log(g.Rpml) / (4g.dpml^3)

function _pml_sigma(ξ, Ltot, g::Grid)
    d, σ₀ = g.dpml, pml_strength(g)
    ξ < d ? σ₀ * (d - ξ)^2 : ξ > Ltot - d ? σ₀ * (ξ - (Ltot - d))^2 : 0.0
end

"""
    second_derivative(grid, axis, ω_pml) -> SparseMatrixCSC{ComplexF64}

PML-stretched, symmetrized −∂²/∂x² along one axis with Dirichlet walls:
`S^{1/2} Dᵀ S′ D S^{1/2}`, where S = 1/(1 + iσ/ω_pml) is evaluated on nodes and S′ on
the staggered half-nodes. The similarity transform with S^{1/2} makes it complex
symmetric (the field is rescaled by S^{-1/2}, which equals 1 outside the PML).
"""
function second_derivative(g::Grid, axis::Integer, ω_pml::Real)
    n, h = g.n[axis], g.h[axis]
    Ltot = g.L[axis] + 2g.dpml
    o = fill(1 / h, n)
    D = spdiagm(n + 1, n, -1 => -o, 0 => o)
    s(ξ) = inv(1 + im * _pml_sigma(ξ, Ltot, g) / ω_pml)
    x = (1:n) .* h
    x′ = ((0:n) .+ 0.5) .* h
    sqrtS = spdiagm(sqrt.(s.(x)))
    S′ = spdiagm(s.(x′))
    sqrtS * (transpose(D) * S′ * D) * sqrtS
end

# Σ_axes I ⊗ … ⊗ D_axis ⊗ … ⊗ I with x fastest (the last Kronecker factor), any dimension
function _axis_sum(g::Grid{N}, op) where {N}
    Is = [sparse(1.0I, n, n) for n in g.n]
    sum(1:N) do axis
        factors = [a == axis ? op(axis) : Is[a] for a in N:-1:1]
        reduce(kron, factors)
    end
end

"""
    laplacian(grid, ω_pml) -> SparseMatrixCSC{ComplexF64}

Discrete −∇² with PMLs on all sides (complex symmetric), acting on `vec` of an array of
`size(grid)` (x fastest).
"""
laplacian(g::Grid, ω_pml::Real) = _axis_sum(g, axis -> second_derivative(g, axis, ω_pml))
