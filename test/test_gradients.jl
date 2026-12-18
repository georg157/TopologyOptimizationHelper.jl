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

    @testset "bandwidth-averaged LDOS (complex frequency)" begin
        for b in (b_real, b_cplx), Qbw in (5.0, 50.0)
            ω̃ = complex_frequency(ω, Qbw)
            L, gε, dω, _ = ldos_gradient(P, ε0, ω̃, b)
            @test L ≈ averaged_ldos(P, ε0, ω, b; q_bandwidth = Qbw)
            fa(ε) = averaged_ldos(P, ε, ω, b; q_bandwidth = Qbw)
            @test check_gradient(fa, gε, ε0; rng)
            @test check_gradient(w -> ldos(P, ε0, w[1] + im * imag(ω̃), b), [dω], [real(ω̃)]; directions = 1, rng)
        end
    end

    @testset "modal LDOS (eigenvector sensitivity)" begin
        for b in (b_real, b_cplx)
            r = resonance(P, ε0, ω; tol = 1e-13)
            L, gm, _, fallback = modal_ldos_gradient(P, ε0, r, b)
            @test !fallback
            fm(ε) = modal_ldos(P, ε, resonance(P, ε, real(r.ω); u_prev = r.u, tol = 1e-13), b)
            @test L ≈ fm(ε0)
            @test check_gradient(fm, gm, ε0; rng)
            @test check_gradient(x -> fm(ε0 .+ x), real.(gm), zeros(n); rng)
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
    # symmetry-reduced variables (with filter + subpixel, the hardest combination)
    gs = Grid((1.6, 1.6); resolution = 10)
    for sym in ((:mirror_x,), (:mirror_x, :mirror_y), (:c4,))
        d = DesignRegion(
            gs,
            box_mask(gs, (1.0, 1.0));
            ε_max = 8 + 0.2im,
            filter_radius = 0.2,
            projection = SubpixelProjection(8.0),
            symmetry = sym,
        )
        p = 0.2 .+ 0.6rand(rng, length(d))
        c = randn(rng, ComplexF64, length(gs))
        @testset "symmetry $sym" begin
            @test check_gradient(
                p -> real(sum(c .* permittivity(d, p))),
                design_vjp(d, p, c),
                p;
                rng,
                h = 1e-7,
                rtol = 1e-4,
            )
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
    cases = [(o, l) for o in (:fixed_frequency_ldos, :resonant_ldos) for l in (false, true)]
    push!(cases, (:modal_ldos, false))    # can be negative on a low-Q start, so no log here
    append!(cases, [(:averaged_ldos, false), (:averaged_ldos, true)])
    for (objective, logscale) in cases
        @testset "$objective log=$logscale" begin
            for mode in (:nearest, :overlap)
                ev = CavityEvaluator(c; objective, logscale, mode, q_bandwidth = 30)
                set_reference!(ev, resonance(c.physics, permittivity(d, p0), ω))
                e = evaluate!(ev, p0)
                # objective and constraint are pure functions of p for a fixed reference
                f(p) = (ev.last = nothing; evaluate!(ev, p).objective)
                fc(p) = (ev.last = nothing; evaluate!(ev, p).constraint)
                # :modal_ldos depends on the eigenvector, polished to round-off (Newton step in
                # refine_resonance); with inverse iteration alone it was noisy at 1e-8 and the
                # 2D :nearest case missed by up to 3e-3
                ftol = objective == :modal_ldos ? 1e-7 : 1e-4
                @test check_gradient(f, e.objective_gradient, p0; rng, h = 1e-6, rtol = ftol)
                @test check_gradient(fc, e.constraint_gradient, p0; rng, h = 1e-6, rtol = 1e-4)
                fw(p) = (ev.last = nothing; evaluate!(ev, p).linewidth)
                @test check_gradient(fw, e.linewidth_gradient, p0; rng, h = 1e-6, rtol = 1e-4)
            end
        end
    end
end

@testset "Purcell mode selection" begin
    # pure function of p: objective, constraint and linewidth gradients match finite differences
    rngp = MersenneTwister(21)          # own stream: leaves the shared one untouched
    g = Grid((1.6, 1.6); resolution = 10)
    d = DesignRegion(
        g,
        box_mask(g, (1.0, 1.0));
        ε_max = 6 + 0.01im,
        filter_radius = 0.15,
        projection = TanhProjection(4.0),
    )
    c = CavityProblem(g, d, point_source(g, center(g)), ω)
    p0 = 0.3 .+ 0.4rand(rngp, length(d))
    for logscale in (false, true)
        ev = CavityEvaluator(c; objective = :resonant_ldos, logscale, mode = :purcell)
        e = evaluate!(ev, p0)
        f(p) = (ev.last = nothing; evaluate!(ev, p).objective)
        fc(p) = (ev.last = nothing; evaluate!(ev, p).constraint)
        fw(p) = (ev.last = nothing; evaluate!(ev, p).linewidth)
        @test check_gradient(f, e.objective_gradient, p0; rng = rngp, h = 1e-6, rtol = 1e-4)
        @test check_gradient(fc, e.constraint_gradient, p0; rng = rngp, h = 1e-6, rtol = 1e-4)
        @test check_gradient(fw, e.linewidth_gradient, p0; rng = rngp, h = 1e-6, rtol = 1e-4)
    end
end

@testset "source pole and pole-matched objective ($(D)D)" for D in (1, 2)
    rngp = MersenneTwister(31)          # own stream: leaves the shared one untouched
    g = D == 1 ? Grid(2.0; resolution = 15) : Grid((1.6, 1.6); resolution = 10)
    d =
        D == 1 ? DesignRegion(g, box_mask(g, 1.4); ε_min = 1, ε_max = 12) :
        DesignRegion(
            g,
            box_mask(g, (1.0, 1.0));
            ε_max = 6 + 0.01im,
            filter_radius = 0.15,
            projection = TanhProjection(4.0),
        )
    c = CavityProblem(g, d, point_source(g, center(g)), ω)
    p0 = 0.3 .+ 0.4rand(rngp, length(d))
    ε0 = permittivity(d, p0)
    @testset "source_pole (holomorphic)" begin
        _, gω̂, _ = source_pole(c.physics, ε0, ω, c.source)
        for w in (1.0, 1.0im)       # Re(w δω̂) checks both the real and the imaginary part
            f(ε) = real(w * source_pole(c.physics, ε, ω, c.source)[1])
            @test check_gradient(f, w .* gω̂, ε0; rng = rngp, h = 1e-7, rtol = 1e-5)
        end
    end
    for q in (nothing, 30)
        @testset "PoleObjective q_bandwidth=$q" begin
            o = PoleObjective(c; q_bandwidth = q)
            gp = zeros(length(p0))
            o(p0, gp)
            @test check_gradient(p -> o(p, zeros(length(p))), gp, p0; rng = rngp, h = 1e-6, rtol = 1e-5)
            if q === nothing    # ∇δ, the stiff direction handed to lbfgs_box
                o(p0, zeros(length(p0)))
                dδ = copy(o.stiff[1])
                @test check_gradient(
                    p -> (o(p, zeros(length(p))); real(o.pole) - ω),
                    dδ,
                    p0;
                    rng = rngp,
                    h = 1e-6,
                    rtol = 1e-5,
                )
                on = PoleObjective(c; pinned = true)
                gt = zeros(length(p0))
                on(p0, gt)
                @test abs(dot(gt, dδ)) <= 1e-10 * norm(gt) * norm(dδ)     # tangent to δ = 0
                @test on.stiff === nothing
                # with pixels at the bounds: tangent on the free pixels, held ones point outward
                pb = clamp.(2 .* rand(rngp, length(p0)) .- 0.5, 0, 1)
                g0 = randn(rngp, length(p0))
                gb = TopologyOptimizationHelper._tangent!(copy(g0), dδ, pb)
                held = ((pb .<= 0) .& (gb .<= 0)) .| ((pb .>= 1) .& (gb .>= 0))
                @test abs(dot(gb .* .!held, dδ .* .!held)) <= 1e-10 * norm(gb) * norm(dδ)
                @test any(held) && any((pb .<= 0) .& .!held)   # both kinds of bound pixel occur
            end
        end
    end
    @testset "retract onto δ = 0" begin
        o = PoleObjective(c; pinned = true)
        # start from a design whose pole lies within its linewidth of ω
        r = optimize_grey(c, p0; maxeval = 300)
        q = retract(o, clamp.(r.p .+ 1e-3 .* randn(rngp, length(p0)), 0, 1))
        o(q, zeros(length(q)))
        @test abs(real(o.pole) - ω) <= 1e-6 * abs(imag(o.pole))
    end
    @testset "optimize_grey leave, optimize_binary" begin
        r = optimize_grey(c, p0; maxeval = 300)
        rl = optimize_grey(c, p0; maxeval = 300, leave = (v, n) -> true)   # leaves on reaching the ridge
        @test rl.evaluations < r.evaluations && abs(rl.constraint) < 1 / rl.Q    # within the linewidth
        if D == 1       # unfiltered pixels: the binary map has no gradient
            @test_throws ArgumentError optimize_binary(c, p0)
        else
            b = optimize_binary(c, p0; maxeval = 300)
            @test 300 <= b.evaluations <= 320 && b.return_code == :MAXEVAL_REACHED   # may finish a retraction
            ρ = TopologyOptimizationHelper.projected_density(TopologyOptimizationHelper._binary(c).design, b.p)
            @test count(x -> 0 < x < 1, ρ) < length(ρ) / 2     # binary up to interface pixels
            @test b.value > 0 && abs(b.constraint) < 1e-3
        end
    end
end
