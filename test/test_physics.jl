# The finite-difference operators: complex symmetric (the adjoint formulas need it), and the
# PML along x is the same in 1D and 2D.
@testset "physics" begin
    ω = 2π
    A1, x1 = Maxwell1d(2.0, ones(round(Int, 3.0 * 20)), ω)
    @test norm(A1 - transpose(A1)) <= 1e-12 * norm(A1)
    A2, x2, y2 = Maxwell2d(1.0, 1.2, ones(round(Int, 2.2 * 20), round(Int, 2.0 * 20)), ω)
    @test norm(A2 - transpose(A2)) <= 1e-12 * norm(A2)
    @test size(A2, 1) == length(x2) * length(y2)

    # kron(D2x, Iy): the off-diagonal blocks of the 2D Laplacian are D2x[i, j] ⋅ I, and they
    # must equal the 1D Laplacian on the same x grid (PML included)
    L, res = 2.0, 20
    M = round(Int, (L + 1) * res)
    A1, _ = Maxwell1d(L, ones(M), ω; resolution = res)
    A2, _, y = Maxwell2d(L, 1.0, ones(round(Int, 2.0 * res), M), ω; resolution = res)
    N = length(y)
    D1, D2 = A1 + ω^2 * I, A2 + ω^2 * I
    @test all(i -> D2[(i - 1) * N + 1, i * N + 1] ≈ D1[i, i + 1], 1:(M - 1))
end
