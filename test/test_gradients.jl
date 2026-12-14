# Every analytic gradient is checked against central finite differences along random
# directions. Problems are tiny so the whole file runs in seconds.

rng = MersenneTwister(10)
ω = 2π

@testset "1D physics" begin
    g = Grid(2.0; resolution = 15)
    P = ScalarHelmholtz(g; ω_pml = ω)
    n = length(g)
    x = coordinates(g)[1]
    ε0 = ComplexF64[abs(xi - 1) < 0.5 ? 5.0 + 0.05im : 1.0 for xi in x] .+ 0.3rand(rng, n)
    b_real = ComplexF64.(point_source(g, center(g)))
    b_cplx = b_real .+ 0.3im .* point_source(g, center(g)[1] + 0.2)

    for (name, b) in (("real source", b_real), ("complex source", b_cplx))
        @testset "LDOS wrt ε, $name" begin
            _, gε, _, _ = ldos_gradient(P, ε0, ω, b)
            f(ε) = ldos(P, ε, ω, b)
            @test check_gradient(f, gε, ε0; rng)                         # complex directions
            fr(x) = ldos(P, ε0 .+ x, ω, b)                               # real directions
            @test check_gradient(fr, real.(gε), zeros(length(ε0)); rng)
        end
        @testset "LDOS wrt ω, $name" begin
            _, _, dω, _ = ldos_gradient(P, ε0, ω, b)
            fω(w) = ldos(P, ε0, w[1], b)
            @test check_gradient(fω, [dω], [ω]; directions = 1, rng)
        end
    end

    @testset "resonance ω₀" begin
        r = resonance(P, ε0, ω)
        gω = resonance_gradient(P, ε0, r)
        track(ε) = resonance(P, ε, real(r.ω); u_prev = r.u).ω
        @test check_gradient(ε -> real(track(ε)), gω, ε0; rng, rtol = 1e-5)
        @test check_gradient(ε -> imag(track(ε)), -im .* gω, ε0; rng, rtol = 1e-5)
    end
end

@testset "design maps" begin
    g = Grid((1.5, 1.2); resolution = 10)
    mask = box_mask(g, (1.0, 0.8))
    projections = [NoProjection(), TanhProjection(6.0; η = 0.4), SubpixelProjection(8.0), SubpixelProjection(Inf)]
    for proj in projections, R in (0.0, 0.2)
        d = DesignRegion(g, mask; ε_min = 1, ε_max = 8 + 0.2im, filter_radius = R, projection = proj)
        p = 0.2 .+ 0.6rand(rng, length(d))
        c = randn(rng, ComplexF64, length(g))          # linear functional f = Re(c⋅ε)
        f(p) = real(sum(c .* permittivity(d, p)))
        gp = design_vjp(d, p, c)
        @testset "$(nameof(typeof(proj))) β=$(hasproperty(proj, :β) ? proj.β : "-") r=$R" begin
            @test check_gradient(f, gp, p; rng, h = 1e-7, rtol = 1e-4)
        end
    end
    # 1D subpixel (no y-gradient)
    g1 = Grid(3.0; resolution = 20)
    d1 = DesignRegion(g1, box_mask(g1, 2.0); filter_radius = 0.1, projection = SubpixelProjection(10.0))
    p1 = rand(rng, length(d1))
    c1 = randn(rng, ComplexF64, length(g1))
    @test check_gradient(
        p -> real(sum(c1 .* permittivity(d1, p))),
        design_vjp(d1, p1, c1),
        p1;
        rng,
        h = 1e-7,
        rtol = 1e-4,
    )
end

@testset "end-to-end objectives ($(D)D)" for D in (1, 2)
    g = D == 1 ? Grid(3.0; resolution = 20) : Grid((1.6, 1.6); resolution = 10)
    mask = D == 1 ? box_mask(g, 2.0) : box_mask(g, (1.0, 1.0))
    proj = D == 1 ? NoProjection() : TanhProjection(4.0)
    d = DesignRegion(g, mask; ε_max = 6 + 0.01im, filter_radius = D == 1 ? 0 : 0.15, projection = proj)
    b = point_source(g, center(g))
    c = CavityProblem(g, d, b, ω)
    p0 = 0.3 .+ 0.4rand(rng, length(d))
    for objective in (:ldos, :resonant_ldos, :q), logscale in (false, true)
        @testset "$objective log=$logscale" begin
            for mode in (:nearest, :overlap)
                ev = CavityEvaluator(c; objective, logscale, mode)
                set_reference!(ev, resonance(c.physics, permittivity(d, p0), ω))
                e = evaluate!(ev, p0)
                # objective and constraint are pure functions of p for a fixed reference
                f(p) = (ev.last = nothing; evaluate!(ev, p).objective)
                fc(p) = (ev.last = nothing; evaluate!(ev, p).constraint)
                @test check_gradient(f, e.objective_gradient, p0; rng, h = 1e-6, rtol = 1e-4)
                @test check_gradient(fc, e.constraint_gradient, p0; rng, h = 1e-6, rtol = 1e-4)
            end
        end
    end
end
