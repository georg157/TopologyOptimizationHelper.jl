# Physical upper bounds on the (bandwidth-averaged) LDOS, by Lagrange duality.
#
# Discrete setting (ScalarHelmholtz): A(ε) = K − ω̃² diag(ε), ε wave-speed corrected. Write ε = ε₀ + χ on the design
# nodes, with ε₀ = ε_min there and χᵢ = ρᵢΔ, Δ = ε_max − ε_min, ρᵢ ∈ [0, 1]. With the
# background Green's function G = A(ε₀)⁻¹, the incident field e = G b and the polarization
# p = χ ⊙ u on the design nodes,
#
#     u = e + ω̃² G P p,      LDOS = Im(b†u) = Im(b†e) + Im(ω̃² wᵀp),   w = Pᵀ G b̄.
#
# Every design satisfies, node by node, Δ p̄ᵢ uᵢ − |pᵢ|² = |pᵢ|²(1/ρᵢ − 1) ∈ ℝ≥0. Summing
# over a cluster of nodes gives a quadratic constraint C(p) with Im C = 0 and Re C ≥ 0; with
# one cluster per subregion these are the "conservation of power" constraints of Kuang &
# Miller, PRL 125, 263607 (2020) and Chao et al., Nat. Rev. Phys. 4, 543 (2022).
# Maximizing the LDOS over *all* p satisfying them is a QCQP; its Lagrange dual
#
#     g(κ) = Im(b†e) − ¼ v(κ)† H(κ)⁻¹ v(κ),   H = Σₖ Herm(κₖ Uₖ) ≺ 0,  Re κₖ ≥ 0,
#
# is an upper bound for every κ in that set, and is minimized here over κ.

# The bound is the minimum over the Lagrange multipliers of the dual of the LDOS problem, with power-conservation constraints
# summed over the clusters. Cost: one solve per design node to form the dense design-region Green's function, then a dense
# Cholesky per dual iteration (about 2000 design nodes takes seconds). symmetric = true puts the dual on the symmetry
# orbits: at least as tight, and with three mirrors about 64× cheaper, which makes 3D problems feasible. With the current
# optimizers info.design is not a better start than a random one (three benchmark cases, src/bounds/README.md).
"""
    ldos_bound(problem; q_bandwidth=Inf, clusters=1, symmetric=false) -> (bound, info)

Upper bound on the LDOS of every structure in the design region, gray or binary, normalized like the results of
`problem`. Needs [`ScalarHelmholtz`](@ref). A design may not be able to reach the bound.

- `q_bandwidth`: a finite value bounds the LDOS averaged over the bandwidth `ω/q_bandwidth`. `Inf` bounds the LDOS at
  the single frequency `ω`; for lossless materials that bound is `Inf`.
- `clusters`: blocks per axis over which power conservation is imposed. More blocks give a tighter bound and take
  longer.
- `symmetric`: for a symmetry-reduced problem, bound only the designs with the symmetry of its field. This is much cheaper in 3D.

`info` holds the multipliers, the number of iterations, whether they converged, and `info.design`, design variables
built from the optimal polarization.
"""
function ldos_bound(c::CavityProblem{<:ScalarHelmholtz}; q_bandwidth::Real = Inf, clusters::Integer = 1)
    q_bandwidth > 0 || throw(ArgumentError("q_bandwidth must be positive"))
    clusters >= 1 || throw(ArgumentError("clusters must be ≥ 1"))
    prob, d = c.physics, c.design
    ω̃ = isfinite(q_bandwidth) ? complex_frequency(c.ω, q_bandwidth) : complex(c.ω)
    ε₀ = copy(d.ε_background)
    ε₀[d.indices] .= d.ε_min
    F = lu(system_matrix(prob, ε₀, ω̃))
    nd = length(d.indices)
    Pd = sparse(1:nd, d.indices, ones(nd), nd, length(c.source))   # design nodes ← unknowns
    _bound(c, F, Pd, sparse(1.0I, nd, nd), ω̃, clusters)
end

# The dual bound from a factorization F of the background system, the map Pd from its
# unknowns to the design nodes, and the design-node orbit map Q (identity: any design;
# the field's symmetry orbits: designs with these symmetries, whose polarizations are p = Q p̂). The reduced QCQP in p̂
# has the same form with U ← QᵀUQ, e ← Qᵀe, w ← Qᵀw and blocks made of whole orbits.
function _bound(c, F, Pd, Q, ω̃, clusters)
    d, b = c.design, c.source
    e = F \ b
    w = Pd * (F \ conj.(b))
    GQ = _design_green(F, Pd, Q)                               # G Q on the design, nd × no
    # the material enters as ε(1 − cε), monotone in ε, so the design still spans [0, Δ]
    cs = _wave_speed_constant(c.physics)
    2cs * real(d.ε_max) < 1 || throw(ArgumentError("the grid is too coarse for ε_max: use a higher resolution"))
    Δ = _compensated(d.ε_max, cs) - _compensated(d.ε_min, cs)
    f₀ = imag(dot(b, e))
    ed = transpose(Q) * (Pd * e)
    lin = transpose(Q) * (conj(-1im * ω̃^2) .* conj.(w))       # LDOS = f₀ + Re(lin† p̂)
    mult = vec(sum(abs2, Q; dims = 1))                               # orbit sizes, QᵀQ = diag(mult)
    U = (Δ * ω̃^2) .* (transpose(Q) * GQ)
    U[diagind(U)] .-= mult
    # blocks of whole orbits: the clusters tile the orbits' first nodes (a fundamental domain)
    Q = sparse(Q)
    first_node = [rowvals(Q)[first(nzrange(Q, o))] for o in 1:size(Q, 2)]
    # every partition gives a valid bound, and finer ones are tighter in exact arithmetic:
    # solve 1, 2, 4, …, clusters (each from the interior start) and keep the smallest, so
    # an inexact minimum on a fine partition can never make the bound worse
    κ, val, iters, converged, blocks = nothing, Inf, 0, false, nothing
    for cl in unique([2 .^ (0:floor(Int, log2(clusters))); clusters])
        fine = _cluster_blocks(d, cl, first_node)
        κl, vl, it, ok = _minimize_dual(U, ed, Δ, Δ * ω̃^2, lin, fine)
        iters += it
        if vl < val || κ === nothing
            κ, val, converged, blocks = κl, vl, ok, fine
        end
    end
    design = isfinite(val) ? _bound_design(d, κ, U, ed, Δ, lin, blocks, Q, mult) : fill(0.5, length(d))
    (val + f₀) / c.ldos_scale, (; design, multipliers = κ, iterations = iters, converged, clusters = length(blocks))
end

# Design variables implied by the dual's optimal polarization p*: on every node the relaxed
# solution has p = χ u with χ = ρΔ, so ρ = Re(p/u)/Δ, clamped to [0, 1] (u = e + ω̃²G p on the
# design, and Qᵀω̃²GQ = (U + QᵀQ)/Δ, so per orbit u = (e + (U p + mult p)/Δ) / mult).
function _bound_design(d::DesignRegion, κ, U, ed, Δ, lin, blocks, Q, mult)
    r = _dual([real.(κ); imag.(κ)], U, ed, Δ, lin, blocks; hessian = false)
    r === nothing && return fill(0.5, length(d))
    p = r[4]
    u = (ed .+ (U * p .+ mult .* p) ./ Δ) ./ mult
    ρ = [iszero(u[i]) ? 0.0 : clamp(real(p[i] / u[i] / Δ), 0, 1) for i in eachindex(p)]
    ε = copy(d.ε_background)
    ε[d.indices] .= d.ε_min .+ (abs.(Q) * ρ) .* (d.ε_max - d.ε_min)
    density_from_permittivity(d, ε)
end

# Symmetry-reduced problems: the same LDOS. By default bounded on the full grid (any design);
# with `symmetric = true` over the designs with the problem's symmetry, on the orbits: one
# reduced solve per orbit (about 64× cheaper with three mirrors), so 3D problems fit.
function ldos_bound(
    c::CavityProblem{<:SymmetryReduced{<:ScalarHelmholtz}};
    symmetric::Bool = false,
    q_bandwidth::Real = Inf,
    clusters::Integer = 1,
)
    prob, d = c.physics, c.design
    if !symmetric
        b = prob.P * (c.source ./ prob.multiplicity)
        return ldos_bound(CavityProblem(prob.full, d, b, c.ω, c.ldos_scale); q_bandwidth, clusters)
    end
    q_bandwidth > 0 || throw(ArgumentError("q_bandwidth must be positive"))
    clusters >= 1 || throw(ArgumentError("clusters must be ≥ 1"))
    ω̃ = isfinite(q_bandwidth) ? complex_frequency(c.ω, q_bandwidth) : complex(c.ω)
    ε₀ = copy(d.ε_background)
    ε₀[d.indices] .= d.ε_min
    F = lu(system_matrix(prob, ε₀, ω̃))
    Pd = prob.P[d.indices, :]
    _bound(c, F, Pd, Pd[:, vec(any(!iszero, Pd; dims = 1))], ω̃, clusters)
end

# G Q on the design nodes: G = Pd A⁻¹ Pdᵀ, one solve per column of Q, in blocks
function _design_green(F, Pd, Q; block = 256)
    nd, no = size(Q)
    GQ = Matrix{ComplexF64}(undef, nd, no)
    PdT = sparse(transpose(Pd))
    for j0 in 1:block:no
        js = j0:min(j0 + block - 1, no)
        GQ[:, js] = Pd * (F \ Matrix{ComplexF64}(PdT * Q[:, js]))
    end
    GQ
end

# Partition the design nodes `nodes` (all by default) into ≈ clusters^N contiguous blocks (by
# grid position); returns positions in `nodes`.
function _cluster_blocks(d::DesignRegion{N}, clusters, nodes = eachindex(d.indices)) where {N}
    cart = CartesianIndices(size(d.grid))[d.indices[nodes]]
    lo = ntuple(k -> minimum(I[k] for I in cart), N)
    hi = ntuple(k -> maximum(I[k] for I in cart), N)
    key(I) = ntuple(k -> min(clusters - 1, fld((I[k] - lo[k]) * clusters, hi[k] - lo[k] + 1)), N)
    groups = Dict{NTuple{N, Int}, Vector{Int}}()
    for (i, I) in enumerate(cart)
        push!(get!(groups, key(I), Int[]), i)
    end
    [groups[k] for k in sort(collect(keys(groups)))]
end
