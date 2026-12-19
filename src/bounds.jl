# Physical upper bounds on the (bandwidth-averaged) LDOS, by Lagrange duality.
#
# Discrete setting (ScalarHelmholtz): A(ε) = K − ω̃² diag(ε). Write ε = ε₀ + χ on the design
# nodes, with ε₀ = ε_min there and χᵢ = ρᵢΔ, Δ = ε_max − ε_min, ρᵢ ∈ [0, 1]. With the
# background Green's function G = A(ε₀)⁻¹, the incident field e = G b and the polarization
# p = χ ⊙ u on the design nodes,
#
#     u = e + ω̃² G P p,      LDOS = Im(b†u) = Im(b†e) + Im(ω̃² wᵀp),   w = Pᵀ G b̄.
#
# Every design satisfies, node by node, Δ p̄ᵢ uᵢ − |pᵢ|² = |pᵢ|²(1/ρᵢ − 1) ∈ ℝ≥0. Summing
# over a cluster of nodes gives a quadratic constraint C(p) with Im C = 0 and Re C ≥ 0; with
# one cluster per subregion these are the "conservation of power" constraints of Kuang &
# Miller, PRL 125, 263607 (2020) and Chao et al., Rep. Prog. Phys. 85, 126401 (2022).
# Maximizing the LDOS over *all* p satisfying them is a QCQP; its Lagrange dual
#
#     g(κ) = Im(b†e) − ¼ v(κ)† H(κ)⁻¹ v(κ),   H = Σₖ Herm(κₖ Uₖ) ≺ 0,  Re κₖ ≥ 0,
#
# is an upper bound for every κ in that set, and is minimized here over κ.

"""
    ldos_bound(problem; q_bandwidth=Inf, clusters=1, symmetric=false) -> (bound, info)

Upper bound on the LDOS enhancement (normalized like the objectives of `problem`) that **any**
structure in the design region could achieve: binary, grayscale or with any symmetry. It is
the minimum over the Lagrange multipliers of the dual of the LDOS problem, with
power-conservation constraints summed over `clusters` × `clusters` blocks of the design region
(1D: `clusters` intervals). More clusters give a tighter, but slower, bound.

- `q_bandwidth < Inf` bounds the bandwidth-averaged LDOS ([`averaged_ldos`](@ref), the
  `:averaged_ldos` objective) with that window.
- `q_bandwidth = Inf` bounds the single-frequency LDOS. That is finite only for lossy
  materials (`imag(ε_max) > 0`). Lossless structures can reach unbounded Q, and the result is
  then `Inf`.

Compare an optimized design's value against the bound to see how much room is left; the
bound is not necessarily attained. `info` holds the multipliers, the number of dual
iterations and whether the dual converged, and `info.design`: design variables built from the
bound's optimal polarization. With the current optimizers it is not a better start than a
random one (measured on the three benchmark cases; see src/README.md).

For a symmetry-reduced problem, `symmetric = true` bounds the designs with the problem's
symmetry only (those the optimizer searches), with the dual on the symmetry orbits: at least
as tight, and with three mirrors about 64× cheaper, which makes 3D problems feasible.

Requires [`ScalarHelmholtz`](@ref) physics. Cost: one solve per design node to form the
dense design-region Green's function, then a dense Cholesky per dual iteration
(about 2000 design nodes takes seconds).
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
# symmetry orbits: symmetric designs, whose polarizations are p = Q p̂). The reduced QCQP in p̂
# has the same form with U ← QᵀUQ, e ← Qᵀe, w ← Qᵀw and blocks made of whole orbits.
function _bound(c, F, Pd, Q, ω̃, clusters)
    d, b = c.design, c.source
    e = F \ b
    w = Pd * (F \ conj.(b))
    GQ = _design_green(F, Pd, Q)                               # G Q on the design, nd × no
    Δ = d.ε_max - d.ε_min
    f₀ = imag(dot(b, e))
    ed = transpose(Q) * (Pd * e)
    lin = transpose(Q) * (conj(-1im * ω̃^2) .* conj.(w))       # LDOS = f₀ + Re(lin† p̂)
    mult = vec(sum(Q; dims = 1))                               # orbit sizes, QᵀQ = diag(mult)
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
    ε[d.indices] .= d.ε_min .+ (Q * ρ) .* Δ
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
    _bound(c, F, prob.P[d.indices, :], symmetry_map(d.grid, d.mask, d.symmetry), ω̃, clusters)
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

# Dual function g(x), x = [Re κ; Im κ] (one complex multiplier per block), with its gradient
# and Hessian, or `nothing` if H(κ) = Σₖ Herm(κₖ Dₖ U) is not negative definite.
#   g = −¼ v†H⁻¹v,  p = −½H⁻¹v,  ∂g/∂xⱼ = Re(p†∂vⱼ) + p†∂Hⱼp = (Re Cₖ, −Im Cₖ),
#   ∂²g/∂xⱼ∂xₗ = −2 Re(qₗ† H⁻¹ qⱼ),  qⱼ = ½∂vⱼ + ∂Hⱼ p   (positive semidefinite: g is convex).
function _dual(x, U, ed, Δ, lin, blocks; hessian = true)
    m = length(blocks)
    κ = complex.(x[1:m], x[(m + 1):end])
    nd = length(ed)
    H = zeros(ComplexF64, nd, nd)
    v = copy(lin)
    for (k, B) in enumerate(blocks)
        H[B, :] .+= κ[k] .* view(U, B, :)
        v[B] .+= (κ[k] * Δ) .* view(ed, B)
    end
    H = (H + H') ./ 2
    ch = cholesky(Hermitian(-H); check = false)               # need −H ≻ 0
    issuccess(ch) || return nothing
    y = ch \ v                                                 # y = −H⁻¹v
    val = real(dot(v, y)) / 4                                  # −¼ v†H⁻¹v
    p = y ./ 2                                                 # maximizer p*
    Up = U * p
    C = [Δ * dot(view(p, B), view(ed, B)) + dot(view(p, B), view(Up, B)) for B in blocks]
    grad = [real.(C); -imag.(C)]
    hessian || return val, grad, nothing, p
    Q = zeros(ComplexF64, nd, 2m)                              # columns qⱼ
    for (k, B) in enumerate(blocks)
        DkP = zeros(ComplexF64, nd)
        DkP[B] .= view(p, B)
        UtDp = U' * DkP
        DUp = zeros(ComplexF64, nd)
        DUp[B] .= view(Up, B)
        Q[B, k] .+= (Δ / 2) .* view(ed, B)
        Q[:, k] .+= (DUp .+ UtDp) ./ 2                          # Herm(DₖU) p
        Q[B, m + k] .+= (im * Δ / 2) .* view(ed, B)
        Q[:, m + k] .+= (im .* DUp .- im .* UtDp) ./ 2          # Herm(i DₖU) p
    end
    Hs = 2 .* real.(Q' * (ch \ Q))                             # −2 Re(Q† H⁻¹ Q) = 2 Re(Q† (−H)⁻¹ Q)
    val, grad, (Hs + Hs') ./ 2, p
end

# Minimize the convex dual over {Re κ ≥ 0, H(κ) ≺ 0}: projected Newton with backtracking
# (infeasible trial points shorten the step). Stops when the Newton decrement is at round-off
# relative to the dual value (duality: the constraint residuals Cₖ(p*) vanish), or when the
# value stalls: with several blocks the minimum can lie on the boundary of {H ≺ 0}, where
# Newton slides along the boundary in vanishing steps while the decrement stays finite
# (measured: the value fixed to 7 digits after ~10 iterations, then 200 more).
function _minimize_dual(U, ed, Δ, Δω̃², lin, blocks; maxiter = 200)
    m = length(blocks)
    # Feasible start, in closed form: with κ₀Δω̃² = i|Δω̃²|,
    #   Herm(κ₀U) = −|Δω̃²| Asym(G) − Re(κ₀) I,   Asym(G) = −G Asym(A₀) G†,
    # which is negative definite whenever the background absorbs (PML, Im ω̃² > 0), and
    # Re κ₀ = Im(Δω̃²)/|Δω̃²| ≥ 0. If even this fails, the problem has no loss channel
    # that the bound can use (lossless and single-frequency): the bound is infinite.
    κ₀ = im * conj(Δω̃²) / abs(Δω̃²)
    # one global multiplier first; with several blocks, start them all from that solution
    x1, f1, it1, ok1 = _newton_dual([real(κ₀), imag(κ₀)], U, ed, Δ, lin, [reduce(vcat, blocks)], maxiter)
    m == 1 && return complex(x1[1], x1[2]) .* ones(1), f1, it1, ok1
    isfinite(f1) || return fill(complex(NaN), m), Inf, it1, false
    x, f, it, ok = _barrier_dual([fill(x1[1], m); fill(x1[2], m)], U, ed, Δ, lin, blocks)
    complex.(x[1:m], x[(m + 1):end]), f, it1 + it, ok
end

# ψ = −logdet(−H(κ)) with its gradient and Hessian in x = [Re κ; Im κ], or `nothing` if
# H ⊀ 0. With W = (−H)⁻¹ and dH = ½(c EₖU + c̄ U†Eₖ) (c = 1 for Re κₖ, i for Im κₖ; Eₖ the
# block's indicator): ∂ψ = tr(W dH) = Re(c Σ_{i∈k} (UW)ᵢᵢ), ∂²ψ = tr(W dH_a W dH_b), which
# reduces to block sums of elementwise products of UW, W, UWU† (one O(n³) pass).
function _logdet_barrier(x, U, blocks)
    m, nd = length(blocks), size(U, 1)
    κ = complex.(x[1:m], x[(m + 1):end])
    H = zeros(ComplexF64, nd, nd)
    for (k, B) in enumerate(blocks)
        H[B, :] .+= κ[k] .* view(U, B, :)
    end
    ch = cholesky(Hermitian(-(H + H') ./ 2); check = false)
    issuccess(ch) || return nothing
    W = inv(ch)
    W = (W + W') ./ 2
    A = U * W
    C = A * U'
    owner = zeros(Int, nd)
    for (k, B) in enumerate(blocks)
        owner[B] .= k
    end
    E = sparse(1:nd, owner, ones(nd), nd, m)
    bs(X) = Matrix(transpose(E) * X * E)
    S1, S2, S3, S4 = bs(A .* transpose(A)), bs(C .* transpose(W)), bs(W .* transpose(C)), bs(A' .* transpose(A'))
    a = transpose(E) * diag(A)
    cs = (1.0 + 0im, 1.0im)
    grad = [real.(a); real.(im .* a)]
    Hs = zeros(2m, 2m)
    for (ia, c) in enumerate(cs), (ib, d) in enumerate(cs)
        Hs[(ia - 1) * m .+ (1:m), (ib - 1) * m .+ (1:m)] .=
            real.(c * d .* S1 .+ c * conj(d) .* S2 .+ conj(c) * d .* S3 .+ conj(c * d) .* S4) ./ 4
    end
    -logdet(ch), grad, (Hs + Hs') ./ 2
end

# Interior-point minimization of the dual: Newton on g(x) + μψ(x) for μ decreasing tenfold,
# from a feasible start. With several blocks the minimum of g lies on the boundary of
# {H ≺ 0}, where plain Newton stalls; the barrier keeps the iterates inside. Every iterate is
# feasible, so the smallest g seen is a valid bound; stops when μ·n ≤ 1e-7|g|.
function _barrier_dual(x, U, ed, Δ, lin, blocks; inner = 100)
    m, nd = length(blocks), size(U, 1)
    r = _dual(x, U, ed, Δ, lin, blocks)
    r === nothing && return x, Inf, 0, false
    best, xbest, total = r[1], x, 0
    μ = 1e-2 * abs(best) / nd
    function φ(x, μ)
        rg = _dual(x, U, ed, Δ, lin, blocks)
        rg === nothing && return nothing
        rb = _logdet_barrier(x, U, blocks)
        rb === nothing && return nothing
        rg[1] + μ * rb[1], rg[2] .+ μ .* rb[2], rg[3] .+ μ .* rb[3], rg[1]
    end
    while μ * nd > 1e-7 * abs(best)
        cur = φ(x, μ)
        cur === nothing && break
        for _ in 1:inner
            total += 1
            v, gr, Hs, gx = cur
            gx < best && ((best, xbest) = (gx, x))
            free = [!(j <= m && x[j] <= 0 && gr[j] > 0) for j in 1:(2m)]
            dir = zeros(2m)
            dir[free] = -((Hs[free, free] + 1e-12 * maximum(abs, diag(Hs)) * I) \ gr[free])
            dec = -dot(gr, dir)
            dec <= 1e-10 * abs(v) && break
            t, accepted = 1.0, false
            local xn, rn
            for _ in 1:60
                xn = [max.(x[1:m] .+ t .* dir[1:m], 0); x[(m + 1):end] .+ t .* dir[(m + 1):end]]
                rn = φ(xn, μ)
                rn !== nothing && rn[1] <= v + 1e-4 * dot(gr, xn .- x) && (accepted = true; break)
                t /= 2
            end
            accepted || break
            x, cur = xn, something(rn)
        end
        cur[4] < best && ((best, xbest) = (cur[4], x))
        μ /= 10
    end
    xbest, best, total, true
end

function _newton_dual(x, U, ed, Δ, lin, blocks, maxiter)
    m = length(blocks)
    r = _dual(x, U, ed, Δ, lin, blocks)
    r === nothing && return x, Inf, 0, false
    f, g, Hs, _ = r
    fhist = Float64[]
    for it in 1:maxiter
        push!(fhist, f)
        length(fhist) > 5 && fhist[end - 5] - f <= 1e-10 * abs(f) && return x, f, it, true
        # active bounds: Re κₖ = 0 with the gradient pushing outward
        free = [!(j <= m && x[j] <= 0 && g[j] > 0) for j in 1:(2m)]
        dir = zeros(2m)
        Hf = Hs[free, free] + 1e-14 * max(maximum(abs, diag(Hs)), floatmin()) * I
        dir[free] = -(Hf \ g[free])
        dec = -dot(g, dir)                                     # Newton decrement²
        dec <= 1e-12 * abs(f) && return x, f, it, true
        t = 1.0
        accepted = false
        local xn, rn
        for _ in 1:60
            xn = [max.(x[1:m] .+ t .* dir[1:m], 0); x[(m + 1):end] .+ t .* dir[(m + 1):end]]
            rn = _dual(xn, U, ed, Δ, lin, blocks)
            if rn !== nothing && rn[1] <= f + 1e-4 * dot(g, xn .- x)
                accepted = true
                break
            end
            t /= 2
        end
        accepted || return x, f, it, abs(dec) <= 1e-8 * abs(f)
        x = xn
        f, g, Hs, _ = rn
    end
    x, f, maxiter, false
end
