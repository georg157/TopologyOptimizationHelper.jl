# K(ε) = Σ_f θ_f(ε) K_f with fixed sparse K_f (face coefficients, cell moduli, ...). The stored
# values are nzval = Φθ, with Φ (stored entries × length θ) built once: assembly is one sparse
# mat-vec into a fixed pattern, and since aᵀKc = Σ_k nzval_k a[I_k] c[J_k], the VJP with
# respect to θ is Φᵀ(a[I] .* c[J]).
struct LinearMatrix
    pattern::SparseMatrixCSC{ComplexF64, Int}   # values unused
    I::Vector{Int}                              # row and column of each stored entry
    J::Vector{Int}
    Φ::SparseMatrixCSC{ComplexF64, Int}
end

# from triples K[rows[t], cols[t]] += vals[t] θ[coef[t]]; the diagonal is always stored, and so are the entries of `also`
function LinearMatrix(n::Integer, rows, cols, coef, vals, nθ::Integer; also = spzeros(n, n))
    rows, cols = [rows; 1:n], [cols; 1:n]
    coef, vals = [coef; ones(Int, n)], [ComplexF64.(vals); zeros(ComplexF64, n)]
    i, j, = findnz(also)
    pattern = sparse([rows; i], [cols; j], ones(ComplexF64, length(rows) + length(i)), n, n)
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
    LinearMatrix(pattern, copy(rv), J, sparse(slot, coef, vals, nnz(pattern), nθ))
end

_assemble(L::LinearMatrix, θ) =
    SparseMatrixCSC(size(L.pattern)..., copy(L.pattern.colptr), copy(L.pattern.rowval), L.Φ * θ)

# physics with K(ε) = Σ θ_f(ε) K_f implement these three
_linear_stiffness(::AbstractResonanceProblem) = nothing
# _stiffness_coefficients(prob, ε) -> θ and _coefficients_vjp(prob, ε, ∂/∂θ) -> ∂/∂ε, with a default below

_linear_stiffness_vjp(p, ε, a, c) =
    (L = _linear_stiffness(p); _coefficients_vjp(p, ε, transpose(L.Φ) * (a[L.I] .* c[L.J])))

# A physics whose K is fixed and whose M(ε) = Σ_f θ_f(ε) M_f is not diagonal implements these three. K is then
# stored on the pattern of M's map, so A = K − ω²M is one mat-vec into a fixed pattern.
_linear_mass(::AbstractResonanceProblem) = nothing
function _mass_coefficients end              # (prob, ε) -> θ
function _mass_coefficients_vjp end          # (prob, ε, ∂/∂θ) -> ∂/∂ε

# K with explicit zeros where only `pattern` has entries
function _on_pattern(K, pattern)
    rows, cols, vals = findnz(K)
    L = LinearMatrix(size(K, 1), rows, cols, ones(Int, length(vals)), vals, 1; also = pattern)
    _assemble(L, [1.0])
end

# `ScalarWave` and `Elasticity2D` take their material as one ε per node, or as `material` gives it for a design:
# [θ; m on the nodes]. For an ε per node they define the head of θ, `_node_stiffness` (the rest is 0: no surfaces),
# its VJP, and the pair (m, m′) of functions, `_node_mass`.
_on_nodes(p, ε) = length(ε) == length(p.grid)
_n_coefficients(p) = size(_linear_stiffness(p).Φ, 2)
function _node_stiffness end
function _node_stiffness_vjp end
function _node_mass end
function _stiffness_coefficients(p::AbstractResonanceProblem, ε)
    _on_nodes(p, ε) || return ε[1:_n_coefficients(p)]
    a = _node_stiffness(p, vec(ε))
    [a; zeros(_n_coefficients(p) - length(a))]
end
_coefficients_vjp(p::AbstractResonanceProblem, ε, gθ) =
    _on_nodes(p, ε) ? _node_stiffness_vjp(p, vec(ε), gθ[1:size(p.average, 1)]) : [gθ; zeros(length(p.grid))]
_mass_on_nodes(p, ε) = _on_nodes(p, ε) ? ComplexF64.(_node_mass(p)[1].(vec(ε))) : ε[(_n_coefficients(p) + 1):end]
_mass_on_nodes_vjp(p, ε, g) = _on_nodes(p, ε) ? g .* _node_mass(p)[2].(vec(ε)) : [zeros(_n_coefficients(p)); g]
