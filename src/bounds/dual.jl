# The convex dual behind the bound, and its minimization.

_multipliers(x) = (m = length(x) ÷ 2; complex.(x[1:m], x[(m + 1):end]))

# The Cholesky factorization of −H(κ), or `nothing` if H is not negative definite
function _cholesky_minus_H(x, U, blocks)
    H = zeros(ComplexF64, size(U))
    for (κ, B) in zip(_multipliers(x), blocks)
        H[B, :] .+= κ .* view(U, B, :)
    end
    ch = cholesky(Hermitian(-(H + H') ./ 2); check = false)
    issuccess(ch) ? ch : nothing
end

# Dual function g(x), x = [Re κ; Im κ] (one complex multiplier per block), with its gradient
# and Hessian, or `nothing` if H(κ) = Σₖ Herm(κₖ Dₖ U) is not negative definite.
#   g = −¼ v†H⁻¹v,  p = −½H⁻¹v,  ∂g/∂xⱼ = Re(p†∂vⱼ) + p†∂Hⱼp = (Re Cₖ, −Im Cₖ),
#   ∂²g/∂xⱼ∂xₗ = −2 Re(qₗ† H⁻¹ qⱼ),  qⱼ = ½∂vⱼ + ∂Hⱼ p   (positive semidefinite: g is convex).
function _dual(x, U, ed, Δ, lin, blocks; hessian = true)
    ch = _cholesky_minus_H(x, U, blocks)
    ch === nothing && return nothing
    m, nd = length(blocks), length(ed)
    κ = _multipliers(x)
    v = copy(lin)
    for (k, B) in enumerate(blocks)
        v[B] .+= (κ[k] * Δ) .* view(ed, B)
    end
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

# Minimize the convex dual over {Re κ ≥ 0, H(κ) ≺ 0}. Every point it visits is feasible, so its value is a valid bound.
function _minimize_dual(U, ed, Δ, Δω̃², lin, blocks)
    # Feasible start, in closed form: with κ₀Δω̃² = i|Δω̃²|,
    #   Herm(κ₀U) = −|Δω̃²| Asym(G) − Re(κ₀) I,   Asym(G) = −G Asym(A₀) G†,
    # which is negative definite whenever the background absorbs (PML, Im ω̃² > 0), and
    # Re κ₀ = Im(Δω̃²)/|Δω̃²| ≥ 0. If even this fails, the problem has no loss channel
    # that the bound can use (lossless and single-frequency): the bound is infinite.
    κ₀ = im * conj(Δω̃²) / abs(Δω̃²)
    # one global multiplier first; with several blocks, start them all from that solution
    everything = [reduce(vcat, blocks)]
    x, r, iterations, converged = _newton(x -> _dual(x, U, ed, Δ, lin, everything), [real(κ₀), imag(κ₀)])
    m = length(blocks)
    r === nothing && return fill(complex(NaN), m), Inf, iterations, false
    m == 1 && return _multipliers(x), r[1], iterations, converged
    x, value, more, converged = _barrier_dual(repeat(x; inner = m), U, ed, Δ, lin, blocks)
    _multipliers(x), value, iterations + more, converged
end

# ψ = −logdet(−H(κ)) with its gradient and Hessian in x = [Re κ; Im κ], or `nothing` if
# H ⊀ 0. With W = (−H)⁻¹ and dH = ½(c EₖU + c̄ U†Eₖ) (c = 1 for Re κₖ, i for Im κₖ; Eₖ the
# block's indicator): ∂ψ = tr(W dH) = Re(c Σ_{i∈k} (UW)ᵢᵢ), ∂²ψ = tr(W dH_a W dH_b), which
# reduces to block sums of elementwise products of UW, W, UWU† (one O(n³) pass).
function _logdet_barrier(x, U, blocks)
    ch = _cholesky_minus_H(x, U, blocks)
    ch === nothing && return nothing
    m, nd = length(blocks), size(U, 1)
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

# Interior-point minimization of the dual: Newton on g(x) + μψ(x) for μ decreasing tenfold, from a feasible start. With several
# blocks the minimum of g lies on the boundary of {H ≺ 0}, where plain Newton stalls; the barrier keeps the iterates inside.
# Keeps the smallest g of all μ; stops when μ·n ≤ 1e-7|g|.
function _barrier_dual(x, U, ed, Δ, lin, blocks)
    nd = size(U, 1)
    start = _dual(x, U, ed, Δ, lin, blocks; hessian = false)
    start === nothing && return x, Inf, 0, false
    best, xbest, total, converged = start[1], x, 0, true
    μ = 1e-2 * abs(best) / nd
    while μ * nd > 1e-7 * abs(best)
        function φ(x)
            rg = _dual(x, U, ed, Δ, lin, blocks)
            rg === nothing && return nothing
            rb = _logdet_barrier(x, U, blocks)
            rb === nothing && return nothing
            rg[1] + μ * rb[1], rg[2] .+ μ .* rb[2], rg[3] .+ μ .* rb[3], rg[1]
        end
        x, r, iterations, converged = _newton(φ, x)
        total += iterations
        r === nothing && return xbest, best, total, false
        r[4] < best && ((best, xbest) = (r[4], x))
        μ /= 10
    end
    xbest, best, total, converged
end

# Projected Newton with backtracking for a convex f over {Re κ ≥ 0}. f(x) returns (value, gradient, Hessian, …), or `nothing` where it is
# not defined, which shortens the step. Stops when the Newton decrement is at round-off relative to the value, or when the value stalls.
# Returns x, f(x) (`nothing`: not defined at the start), the number of iterations and whether it converged.
function _newton(f, x; maxiter = 200)
    r = f(x)
    r === nothing && return x, nothing, 0, false
    m = length(x) ÷ 2
    values = Float64[]
    for it in 1:maxiter
        value, gradient, H = r
        push!(values, value)
        length(values) > 5 && values[end - 5] - value <= 1e-10 * abs(value) && return x, r, it, true
        # active bounds: Re κₖ = 0 with the gradient pushing outward
        free = [!(j <= m && x[j] <= 0 && gradient[j] > 0) for j in 1:(2m)]
        step = zeros(2m)
        step[free] = -((H[free, free] + 1e-14 * max(maximum(abs, diag(H)), floatmin()) * I) \ gradient[free])
        decrement = -dot(gradient, step)                       # squared
        decrement <= 1e-12 * abs(value) && return x, r, it, true
        t, next = 1.0, nothing
        for _ in 1:60
            xn = [max.(x[1:m] .+ t .* step[1:m], 0); x[(m + 1):end] .+ t .* step[(m + 1):end]]
            rn = f(xn)
            if rn !== nothing && rn[1] <= value + 1e-4 * dot(gradient, xn .- x)
                next = (xn, rn)
                break
            end
            t /= 2
        end
        next === nothing && return x, r, it, abs(decrement) <= 1e-8 * abs(value)
        x, r = next
    end
    x, r, maxiter, false
end
