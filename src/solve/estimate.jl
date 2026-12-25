# The source pole at a design near an already factorized one, without a factorization.
#
# Between designs only the mass in R(ω) changes (`Restricted`: K fixed), by −ω²ΔM with ΔM sparse. The three fields of
# `source_pole` are projected onto a space Q (QᵀAQ a = Qᵀr, as A = Aᵀ), at first the fields of the factorized design. Each round
# adds D = F⁻¹E, with E the three residuals; A D = E − ω²ΔM D needs no product with A.
struct Nearby
    F::Any                      # factorization of A at the design ...
    M::SparseMatrixCSC{ComplexF64, Int}      # ... with this mass
    V::Matrix{ComplexF64}       # its fields v, y, w and A times each
    AV::Matrix{ComplexF64}
end

# `pole` is what `source_pole` returned with F. `nothing` where K moves with the design: then there is no estimate.
function _nearby(q::Condensed, ε, F, pole)
    q.inner isa Restricted || return nothing
    Nearby(F, mass(q.inner, ε), pole[3], pole[4])
end

# (ω̂₀, gω̂₀) as from `source_pole`, or `nothing` if `most` rounds do not settle it. `tol`: the last change of ω̂₀, in
# half-widths. Its value barely matters (0.03 to 1 gave the same optimizations): the caller solves exactly afterwards.
function _estimate_pole(N::Nearby, q, ε, b; near_field = nothing, most = 6, tol = 0.3)
    ω = q.ω
    M = mass(q.inner, ε)                  # always on the pattern of N.M
    ΔA = SparseMatrixCSC(size(M)..., M.colptr, M.rowval, -ω^2 .* (M.nzval .- N.M.nzval))
    n = sqrt.(sum(abs2, N.V; dims = 1))
    f = qr(N.V ./ n)
    Q = Matrix(f.Q)
    AQ = (N.AV ./ n) / f.R .+ ΔA * Q
    last = complex(Inf)
    U, AU, E = (zeros(ComplexF64, length(b), 3) for _ in 1:3)
    for round in 0:most
        L = lu(transpose(Q) * AQ; check = false)
        r, Mv, h = b, b, b
        for j in 1:3
            a = L \ (transpose(Q) * r)
            U[:, j] = Q * a
            AU[:, j] = AQ * a
            E[:, j] = r .- AU[:, j]
            j == 3 && break
            r = _add_rim!(M * view(U, :, j), q, q.Σ1, view(U, :, j))
            j == 1 ? (Mv = r; h = _curvature_times(q, view(U, :, 1))) : (r .+= h)
        end
        num, den = _quotient(ω, b, view(U, :, 1), view(U, :, 2), Mv, h, near_field)
        ω̂ = sqrt(ω^2 + num / den)
        abs(ω̂ - last) <= tol * abs(imag(ω̂)) &&
            return _pole_gradient(q, ε, ω, b, U[:, 1], U[:, 2], U[:, 3], Mv, h, near_field)
        last = ω̂
        round == most && break
        D = (N.F \ E)::Matrix{ComplexF64}
        AD = E .+ ΔA * D
        s = sqrt.(sum(abs2, D; dims = 1))
        D ./= s
        AD ./= s
        all(isfinite, D) || return nothing
        for _ in 1:2
            c = Q' * D
            D .-= Q * c
            AD .-= AQ * c
        end
        f = qr(D)
        Q, AQ = hcat(Q, Matrix(f.Q)), hcat(AQ, AD / f.R)
    end
    nothing
end
