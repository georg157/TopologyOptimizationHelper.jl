# The resonance a source sees near ω, without an eigensolve, and the field at a nearby frequency.

"""
    source_pole(prob, ε, ω, b; F) -> (ω̂₀, gω̂₀, [v y w], A[v y w])

The resonance that the source `b` excites near `ω`, without an eigensolve. Two steps of
inverse iteration from `b`, `v = A⁻¹b` and `y = A⁻¹Mv`, give the Rayleigh quotient

    λ̂₀ = ω² + vᵀMv / vᵀMy,    ω̂₀ = √λ̂₀.

With `G(λ) = bᵀA(λ)⁻¹b` (λ = ω²), `vᵀMv = G′` and `2vᵀMy = G″`, so `λ̂₀ − λ = 2G′/G″`: the
pole of `G ≈ a + c/(λ₀ − λ)`, exact for one resonance on any smooth background. Each mode
enters weighted by its coupling to `b` and by its distance from ω, so ω̂₀ is the mode the
source sees; when no single mode dominates (a gray start) it is an effective, broad pole.

`gω̂₀` is the holomorphic derivative, δω̂₀ = Σ gω̂₀ δε; it costs one more solve, `w = A⁻¹My`.
Three solves in all, on one factorization `F` of `A(ε, ω)`; the three fields and A times each are returned too.
"""
function source_pole(prob::AbstractResonanceProblem, ε, ω, b; F = _factor(system_matrix(prob, ε, ω)))
    v = (F \ b)::Vector{ComplexF64}
    Mv = _mass_times(prob, ε, v)
    y = (F \ Mv)::Vector{ComplexF64}
    h = _curvature_times(prob, v)      # 0 when A is linear in ω²
    r = _mass_times(prob, ε, y) .+ h
    w = (F \ r)::Vector{ComplexF64}
    (_pole_gradient(prob, ε, ω, v, y, w, Mv, h)..., hcat(v, y, w), hcat(b, Mv, r))
end

# N and D of λ̂₀ = ω² + N/D
_quotient(v, y, Mv, h) = (sum(v .* Mv), sum(y .* Mv) + sum(v .* h))

# The pole and its gradient from the three fields
function _pole_gradient(prob, ε, ω, v, y, w, Mv, h)
    N, D = _quotient(v, y, Mv, h)
    ω̂ = sqrt(ω^2 + N / D)
    # aᵀ δA c = δ(aᵀKc) − ω² δ(aᵀMc) and δv = −A⁻¹ δA v:
    #   δN = vᵀδM v − 2 yᵀδA v,   δD = 2 vᵀδM y − 2 wᵀδA v − yᵀδA y
    # and δω̂ = (δN/D − N δD/D²)/2ω̂: one VJP of all five bilinear terms, (α_K, β_M, a, c)
    cN, cD = 1 / (2ω̂ * D), -N / (2ω̂ * D^2)
    terms = ((0, cN, v, v), (-2cN, 2ω^2 * cN, y, v), (0, 2cD, v, y), (-2cD, 2ω^2 * cD, w, v), (-cD, ω^2 * cD, y, y))
    ω̂, _bilinear_vjp(prob, ε, terms)
end

# v = A⁻¹b from the span of the columns of `V` and a factorization `F` of a nearby matrix, or
# `nothing` if factorizing A is cheaper. The choice is about cost only: v is accepted when both
# ways give the same objective in double precision.
#
# Galerkin projection gives v with residual r = b − Av ⟂ span (without conjugation), so, as A = Aᵀ,
#     bᵀA⁻¹b − bᵀv = rᵀA⁻¹r :   the LDOS error is second order in the field error e = A⁻¹r.
# d = F⁻¹r measures e. (On the resonance, which dominates, it overestimates it: ω + iW is farther
# from the pole than ω is.) With ‖d‖ ≤ √eps ‖v‖ the gradient is exact to √eps and the LDOS to
# round-off. Otherwise d joins the span. The errors fall geometrically; when at the measured rate
# `most` directions would not do, the work is better spent on factorizing A.
function _solve_in_span(A, b, V, F; tol = sqrt(eps()), most = 8)
    Q = Matrix(qr(V ./ sqrt.(sum(abs2, V; dims = 1))).Q)
    AQ = transpose(A) * Q              # = A Q, and faster for a sparse A
    last = Inf
    while true
        a = (transpose(Q) * AQ) \ (transpose(Q) * b)
        v = Q * a
        d = (F \ (b - AQ * a))::Vector{ComplexF64}
        e = norm(d) / norm(v)
        e <= tol && return v
        k = most - size(Q, 2)
        # NaN (nothing resolvable) must give up too
        (k > 0 && e < last && (last == Inf || e * (e / last)^k <= tol)) || return nothing
        last = e
        q = normalize(d)
        for _ in 1:2                   # Gram–Schmidt, twice: orthogonal to round-off
            q = normalize(q - Q * (Q' * q))
        end
        Q, AQ = hcat(Q, q), hcat(AQ, transpose(A) * q)
    end
end
