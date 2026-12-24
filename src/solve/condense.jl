# Condensation: eliminate, once, every unknown the design cannot reach.

"""
    Condensed(prob, design, ω, Γ, b; tol=1e-10)

`prob` restricted to the unknowns `keep` that the `design` (or the source `b`) touches, with
the rest of the grid (air, fixed structures, PML) eliminated. With λ = ω² and the exterior E
fixed, `A(λ)x = b` on `keep` reads

    R(λ) x = b,   R(λ) = A_II(λ) − Σ(λ),   Σ(λ) = A_IE A_EE(λ)⁻¹ A_EI.

`Σ` does not depend on the design, and it is nonzero only between the unknowns next to the
exterior (the `rim`). It is needed only on the segment from ω to ω + iΓ, where the optimizer
places its window, and is smooth there: it is sampled at a few points and interpolated by a
polynomial in λ. Points are added until the polynomial predicts the next sample to `tol`.

`R` is complex symmetric but no longer linear in λ: `−R′` plays the part of the mass
(`_mass_times`), and `½Σ″` corrects the third pole solve (`_curvature_times`). All
derivatives are those of the polynomial, so objective and gradient agree to rounding.

In 3D about a tenth of the unknowns remain. If a sharp resonance of the exterior sits so close
to ω that no short polynomial fits, every unknown is kept: slower, but still exact. See
`condense`.
"""
struct Condensed{P <: AbstractResonanceProblem} <: AbstractResonanceProblem
    inner::P                                    # physics holding A_II: restricted to `keep` if it can be
    ω::Float64
    keep::Vector{Int}                           # the kept unknowns, numbered as in `prob` ...
    at::Vector{Int}                             # ... and as in `inner`
    pattern::SparseMatrixCSC{ComplexF64, Int}   # of R; values unused
    from::Vector{Int}                           # stored entries of `inner`'s A inside keep × keep ...
    to::Vector{Int}                             # ... and their positions in R
    rim::Vector{Int}                            # kept unknowns next to the exterior
    lower::Vector{Int}                          # positions in R of the lower triangle of rim × rim ...
    upper::Vector{Int}                          # ... and of its mirror image
    nodes::Vector{ComplexF64}                   # sample points λ
    Σ::Matrix{ComplexF64}                       # divided differences of Σ (a column each, lower triangle)
    Σ1::Vector{ComplexF64}                      # Σ′ and Σ″/2 at ω²
    Σ2::Vector{ComplexF64}
end

function Condensed(prob::AbstractResonanceProblem, design::DesignRegion, ω::Real, Γ::Real, b; tol = 1e-10)
    # the entries of A that move with the design: compare two generic designs
    ε0, moves = material(prob, design, zeros(length(design))), _design_entries(prob, design)
    ε(s) = (e = copy(ε0); e[moves] .+= [1 + mod(s * i, 1) for i in eachindex(moves)]; e)
    ε1 = ε(0.618034)
    A, A2 = system_matrix(prob, ε1, ω), system_matrix(prob, ε(0.414214), ω)
    kept = b .!= 0
    for j in 1:size(A, 2), k in nzrange(A, j)
        A.nzval[k] == A2.nzval[k] || (kept[j] = kept[rowvals(A)[k]] = true)
    end
    keep, out = findall(kept), findall(.!kept)
    rim = findall(>(0), diff(A[out, keep].colptr))
    old = Ref{Any}(nothing)           # the analysis of the first sample serves all: same pattern
    fit = try
        _interpolate(λ -> _exterior(prob, ε1, sqrt(λ), out, keep[rim], old), ω, Γ, tol)
    finally
        _discard(old[])
    end
    if fit === nothing
        @warn "a sharp resonance outside the design sits near ω: solving on the whole grid"
        keep, rim = collect(1:size(A, 1)), Int[]
        fit = [ComplexF64(ω^2)], zeros(ComplexF64, 0, 1)
    end
    nodes, Σ = fit

    small = _restrict(prob, keep)
    inner, at = small === nothing ? (prob, keep) : (small, collect(eachindex(keep)))
    A = system_matrix(inner, ε1, ω)
    pos = zeros(Int, size(A, 1))
    pos[at] = eachindex(at)
    I, J, from = Int[], Int[], Int[]
    for j in at, k in nzrange(A, j)
        i = rowvals(A)[k]
        pos[i] > 0 && (push!(I, pos[i]); push!(J, pos[j]); push!(from, k))
    end
    nr = length(rim)
    BI, BJ = repeat(rim; outer = nr), repeat(rim; inner = nr)
    pattern = sparse([I; BI], [J; BJ], ones(ComplexF64, length(I) + nr^2), length(keep), length(keep))
    slot(i, j) = (r = nzrange(pattern, j); first(r) - 1 + searchsortedfirst(view(rowvals(pattern), r), i))
    lower = Int[slot(rim[i], rim[j]) for j in 1:nr for i in j:nr]
    upper = Int[slot(rim[j], rim[i]) for j in 1:nr for i in j:nr]
    _, d1, d2 = _newton_basis(nodes, ω^2)
    Condensed(inner, Float64(ω), keep, at, pattern, from, slot.(I, J), rim, lower, upper, nodes, Σ, Σ * d1, Σ * d2)
end

# Σ(ω²) between the unknowns `rim`: its lower triangle, column by column
function _exterior(prob, ε, ω, out, rim, old)
    A = system_matrix(prob, ε, ω)
    Σ, old[] = _eliminated(_FACTORIZE[], A[[out; rim], [out; rim]], length(out), old[])
    ComplexF64[(Σ[i, j] + Σ[j, i]) / 2 for j in eachindex(rim) for i in j:length(rim)]
end

# A_IE A_EE⁻¹ A_EI, with E the first `n` unknowns of A and I the others, and what the next call with the same pattern
# takes as `old` (`_discard` it after the last)
function _eliminated(backend, A, n, old = nothing; batch = 64)
    E, I = 1:n, (n + 1):size(A, 1)
    F, B = backend(A[E, E], old), A[E, I]
    Σ = zeros(ComplexF64, length(I), length(I))
    for js in Iterators.partition(eachindex(I), batch)
        Σ[:, js] = transpose(B) * (F \ Matrix(B[:, js]))
    end
    Σ, F
end
_discard(old) = nothing

# Newton interpolation of f(λ), λ = (ω + iΓt)², on t ∈ [0, 1] at Leja points (each new point
# is the one farthest, in the product sense, from the earlier ones; the first is t = 0).
# `nothing` if 30 points are not enough.
function _interpolate(f, ω, Γ, tol)
    λ(t) = ComplexF64(ω + im * Γ * t)^2
    grid = range(0, 1, 513)
    ts, nodes = [0.0], [λ(0.0)]
    Σ = reshape(f(nodes[1]), :, 1)
    scale = norm(Σ)
    scale == 0 && return nodes, Σ
    while length(nodes) < 30
        push!(ts, argmax(t -> prod(abs(t - s) for s in ts), grid))
        n = first(_newton_basis([nodes; 0], λ(ts[end])))
        miss = f(λ(ts[end])) - Σ * n[1:(end - 1)]
        push!(nodes, λ(ts[end]))
        Σ = hcat(Σ, miss ./ n[end])
        norm(miss) <= tol * scale && return nodes, Σ
    end
    nothing
end

# Values, first derivatives and halved second derivatives at λ of the Newton polynomials
# 1, (λ−λ₁), (λ−λ₁)(λ−λ₂), …
function _newton_basis(nodes, λ)
    n, d, h = ComplexF64[1], ComplexF64[0], ComplexF64[0]
    for z in nodes[1:(end - 1)]
        a = λ - z
        push!(h, a * h[end] + d[end])
        push!(d, a * d[end] + n[end])
        push!(n, a * n[end])
    end
    n, d, h
end

parameter_length(p::Condensed) = parameter_length(p.inner)
system_size(p::Condensed) = length(p.keep)

function system_matrix(p::Condensed, ε, ω)
    A = system_matrix(p.inner, ε, ω)
    R = SparseMatrixCSC(size(p.pattern)..., p.pattern.colptr, p.pattern.rowval, zeros(ComplexF64, nnz(p.pattern)))
    @inbounds for (f, t) in zip(p.from, p.to)
        R.nzval[t] = A.nzval[f]
    end
    s = ω == p.ω ? view(p.Σ, :, 1) : p.Σ * first(_newton_basis(p.nodes, ω^2))
    @inbounds for q in eachindex(s)
        l, u = p.lower[q], p.upper[q]
        R.nzval[l] -= s[q]
        l == u || (R.nzval[u] -= s[q])
    end
    R
end

_factor(p::Condensed, A, F) = _FACTORIZE[](A, F; dense_block = !isempty(p.rim))

# y += S x on the rim, S symmetric and given by its lower triangle
function _add_rim!(y, p::Condensed, s, x)
    q = 0
    @inbounds for j in eachindex(p.rim)
        rj = p.rim[j]
        q += 1
        t = s[q] * x[rj]
        for i in (j + 1):length(p.rim)
            q += 1
            ri = p.rim[i]
            y[ri] += s[q] * x[rj]
            t += s[q] * x[ri]
        end
        y[rj] += t
    end
    y
end

# −R′(λ) x, and ½Σ″(ω²) x
function _mass_times(p::Condensed, ε, x, ω = p.ω)
    s = ω == p.ω ? p.Σ1 : p.Σ * _newton_basis(p.nodes, ω^2)[2]
    _add_rim!(_mass_times(p.inner, ε, _lift(p, x))[p.at], p, s, x)
end
_curvature_times(p::Condensed, x) = _add_rim!(zeros(ComplexF64, length(x)), p, p.Σ2, x)
_bilinear_mass(p::Condensed, ε, a, c, ω = p.ω) = sum(a .* _mass_times(p, ε, c, ω))

# Only A_II depends on ε, so gradients need the fields on `keep` alone
_lift(p::Condensed, x) = (z = zeros(ComplexF64, system_size(p.inner)); z[p.at] = x; z)
_bilinear_vjp(p::Condensed, ε, terms) =
    _bilinear_vjp(p.inner, ε, map(((α, β, a, c),) -> (α, β, _lift(p, a), _lift(p, c)), terms))
