# The direct solvers behind every solve, symbolic reuse, and the averaged LDOS.

ω = 2π

@testset "one pole solve per evaluation, symbolic reuse" begin
    g = Grid((1.6, 1.6); resolution = 10)
    d = DesignRegion(g, box_mask(g, (1.0, 1.0)); ε_max = 6)
    c = CavityProblem(g, d, point_source(g, center(g)), ω)
    o = PoleObjective(c)
    p = fill(0.5, length(d))
    o(p, zeros(length(p)))
    F1 = o.factorization
    o(p .+ 0.01, zeros(length(p)))
    @test o.factorization === F1                        # reused object (lu!)
    @test o.factorizations == 2
end

@testset "averaged LDOS = Lorentzian average of the LDOS" begin
    g = Grid(5.0; resolution = 30)
    P = ScalarHelmholtz(g; ω_pml = ω)
    b = ComplexF64.(point_source(g, center(g)))
    ε = ComplexF64[fabry_perot_permittivity(5.0, x; n = 2) for x in coordinates(g)[1]]   # Q ≈ 2.5e3
    Qbw = 100.0
    Γ = ω / 2Qbw
    N = 4000                                       # ω′ = ω + Γ tan θ makes the weight uniform in θ
    θs = range(-π / 2, π / 2; length = N + 2)[2:(end - 1)]
    avg = sum(ldos(P, ε, ω + Γ * tan(θ), b) for θ in θs) / N
    # agreement up to O(1/q_bandwidth): the PML is stretched at a fixed ω_pml
    @test averaged_ldos(P, ε, ω, b; q_bandwidth = Qbw) ≈ avg rtol = 2e-2
    # saturation: a Q ≈ 4e7 cavity gains nothing beyond Q_eff ≈ q_bandwidth
    εhi = ComplexF64[fabry_perot_permittivity(5.0, x) for x in coordinates(g)[1]]
    r = resonance(P, εhi, ω)
    lo = averaged_ldos(P, εhi, real(r.ω), b; q_bandwidth = 1e3)
    hi = averaged_ldos(P, εhi, real(r.ω), b; q_bandwidth = 1e4)
    @test 5 < hi / lo < 15                         # ∝ q_bandwidth, not ∝ Q ≈ 4e7
    @test averaged_ldos(P, εhi, real(r.ω), b; q_bandwidth = 1e3) < 1e-3 * ldos(P, εhi, real(r.ω), b)
end

@testset "default linear solver" begin
    # UMFPACK is the default, also with Pardiso installed, and stays after an error
    @test_throws ArgumentError set_linear_solver!(:nonsense)
    Uriel.Solve.Pardiso.mkl_is_available() || @test_throws "needs MKL" set_linear_solver!(:pardiso)
    @test Uriel.Solve._FACTORIZE[] === Uriel.Solve._umfpack
end

# There is no MKL for macOS
Uriel.Solve.Pardiso.mkl_is_available() && @testset "linear solver backends (UMFPACK, Pardiso)" begin
    g = Grid((2.0, 2.0); resolution = 12)
    design = DesignRegion(g, box_mask(g, (1.4, 1.4)); ε_max = 6 + 1e-4im, filter_radius = 0.1)
    c = CavityProblem(g, design, point_source(g, center(g) .+ (0.3, -0.2)), ω)
    rng = MersenneTwister(5)
    p1, p2 = rand(rng, length(design)), rand(rng, length(design))
    ε1, ε2 = permittivity(design, p1), permittivity(design, p2)
    b = ComplexF64.(c.source)
    direct(ε, w) = lu(system_matrix(c.physics, ε, w)) \ b
    @test set_linear_solver!(:pardiso; threads = 2) == :pardiso
    try
        # MKL's own routines keep to the same number of threads
        @test ccall((:MKL_Get_Max_Threads, Uriel.Solve.Pardiso.libmkl_rt), Cint, ()) == 2
        F = Uriel.Solve._factor(system_matrix(c.physics, ε1, ω))
        @test F \ b ≈ direct(ε1, ω) rtol = 1e-10
        @test F \ [b 2b] ≈ [direct(ε1, ω) 2direct(ε1, ω)] rtol = 1e-10       # several right-hand sides
        F2 = Uriel.Solve._FACTORIZE[](system_matrix(c.physics, ε2, ω), F)              # numerical phase only
        @test F2 === F
        @test F2 \ b ≈ direct(ε2, ω) rtol = 1e-10
        # the same optimization as with UMFPACK, to round-off along a short run
        rp = optimize_gray(c, fill(0.5, length(design)); maxeval = 30)
        set_linear_solver!(:umfpack)
        ru = optimize_gray(c, fill(0.5, length(design)); maxeval = 30)
        @test rp.value ≈ ru.value rtol = 1e-6
    finally
        set_linear_solver!(:umfpack)
    end
end
