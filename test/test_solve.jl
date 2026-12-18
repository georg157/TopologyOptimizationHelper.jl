# Every gradient against finite differences (real perturbations of ε, as the optimizers use).
@testset "solve: gradients" begin
    ω = 2π
    L, res = 2.0, 15
    n = round(Int, (L + 1) * res)
    rng = MersenneTwister(3)
    b = zeros(n)
    b[n ÷ 2] = 1
    for loss in (0.0, 0.05)
        ε0 = 1 .+ 5rand(rng, n) .+ loss * im
        A0, _ = Maxwell1d(L, ε0, ω; resolution = res)
        D² = A0 + ω^2 * spdiagm(ε0)
        Aof(ε) = D² - ω^2 * spdiagm(ε)
        ldos(ε) = ∇_ε_LDOS(Aof(ε), ω, b)[1]
        @testset "∇_ε_LDOS, loss $loss" begin
            _, g = ∇_ε_LDOS(A0, ω, b)
            @test check_gradient(ldos, g, ε0; rng)
        end
        @testset "∇_ε_LDOS in ρ (ε = c ρ + 1), loss $loss" begin
            c = 11 + 10loss * im
            ρ0 = rand(rng, n)
            _, gρ = ∇_ε_LDOS(Aof(c .* ρ0 .+ 1), ω, b; c)
            @test check_gradient(ρ -> ldos(c .* ρ .+ 1), gρ, ρ0; rng)
        end
        @testset "∇_ω_LDOS, loss $loss" begin
            f(w) = ∇_ε_LDOS(D² - w[1]^2 * spdiagm(ε0), w[1], b)[1]
            @test check_gradient(f, [∇_ω_LDOS(A0, ε0, ω, b)], [ω]; rng, directions = 1)
        end
        @testset "Eigengradient (Re and Im ω₀), loss $loss" begin
            ω₀, gω = Eigengradient(A0, ε0, ω, b)
            fr(ε) = real(Eigengradient(Aof(ε), ε, ω, b)[1])
            fi(ε) = imag(Eigengradient(Aof(ε), ε, ω, b)[1])
            @test check_gradient(fr, gω, ε0; rng)
            @test check_gradient(fi, -im .* gω, ε0; rng)
        end
        @testset "Improved_∇_ε_LDOS (LDOS at Re ω₀), loss $loss" begin
            _, g, _ = TOH.Improved_∇_ε_LDOS(D², ε0, ω, b, b)
            f(ε) = TOH.Improved_∇_ε_LDOS(D², ε, ω, b, b)[1]
            @test check_gradient(f, g, ε0; rng)
        end
    end
end

@testset "solve: the grid and PML arguments reach every operator" begin
    ω, L, res = 2π, 2.0, 15
    n = round(Int, (L + 2 * 2) * res)          # dpml = 2 (the default of these helpers)
    ε = ComplexF64[abs(x - L / 2) < 0.4 ? 6.0 : 1.0 for x in ((1:n) ./ (n + 1) .* (L + 4) .- 2)]
    b = zeros(n)
    b[n ÷ 2] = 1
    ω₀ = Maxwell_omega(L, ε, ω, b; resolution = res)
    A₀, _ = Maxwell1d(L, ε, real(ω₀); resolution = res, dpml = 2, ω_pml = ω)
    @test Just_Improved_LDOS(L, ε, ω, b; resolution = res) ≈ ∇_ε_LDOS(A₀, real(ω₀), b)[1]
end
