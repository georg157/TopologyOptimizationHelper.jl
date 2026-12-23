# K(ε) = Σ_f θ_f(ε) K_f with fixed sparse K_f (face coefficients, cell moduli, ...). The stored
# values are nzval = Φθ, with Φ (stored entries × length θ) built once: assembly is one sparse
# mat-vec into a fixed pattern, and since aᵀKc = Σ_k nzval_k a[I_k] c[J_k], the VJP with
# respect to θ is Φᵀ(a[I] .* c[J]).
struct LinearStiffness
    pattern::SparseMatrixCSC{ComplexF64, Int}   # values unused
    I::Vector{Int}                              # row and column of each stored entry
    J::Vector{Int}
    Φ::SparseMatrixCSC{ComplexF64, Int}
end

# from triples K[rows[t], cols[t]] += vals[t] θ[coef[t]]; the diagonal is always stored
function LinearStiffness(n::Integer, rows, cols, coef, vals, nθ::Integer)
    rows, cols = [rows; 1:n], [cols; 1:n]
    coef, vals = [coef; ones(Int, n)], [ComplexF64.(vals); zeros(ComplexF64, n)]
    pattern = sparse(rows, cols, ones(ComplexF64, length(rows)), n, n)
    rv = rowvals(pattern)
    slot = similar(rows)
    for t in eachindex(rows)
        r = nzrange(pattern, cols[t])
        slot[t] = first(r) - 1 + searchsortedfirst(view(rv, r), rows[t])
    end
    J = similar(rv)
    for j in 1:n, k in nzrange(pattern, j)
        J[k] = j
    end
    LinearStiffness(pattern, copy(rv), J, sparse(slot, coef, vals, nnz(pattern), nθ))
end

_assemble(L::LinearStiffness, θ) =
    SparseMatrixCSC(size(L.pattern)..., copy(L.pattern.colptr), copy(L.pattern.rowval), L.Φ * θ)

# physics with K(ε) = Σ θ_f(ε) K_f implement these three
_linear_stiffness(::AbstractResonanceProblem) = nothing
function _stiffness_coefficients end         # (prob, ε) -> θ
function _coefficients_vjp end               # (prob, ε, ∂/∂θ) -> ∂/∂ε

_linear_stiffness_vjp(p, ε, a, c) =
    (L = _linear_stiffness(p); _coefficients_vjp(p, ε, transpose(L.Φ) * (a[L.I] .* c[L.J])))
