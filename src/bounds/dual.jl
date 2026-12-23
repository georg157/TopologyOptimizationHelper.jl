# The convex dual behind the bound, and its minimization.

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
