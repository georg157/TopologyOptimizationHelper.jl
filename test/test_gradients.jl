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
            L, gε, dω, dW = ldos_gradient(P, ε0, ω̃, b)
            @test L ≈ averaged_ldos(P, ε0, ω, b; q_bandwidth = Qbw)
            fa(ε) = averaged_ldos(P, ε, ω, b; q_bandwidth = Qbw)
            @test check_gradient(fa, gε, ε0; rng)
            @test check_gradient(w -> ldos(P, ε0, w[1] + im * imag(ω̃), b), [dω], [real(ω̃)]; directions = 1, rng)
            @test check_gradient(w -> ldos(P, ε0, real(ω̃) + im * w[1], b), [dW], [imag(ω̃)]; directions = 1, rng)
        end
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
    # 3D subpixel: the interface normal has a z component
    g3 = Grid((0.8, 0.8, 0.8); resolution = 8)
    d3 = DesignRegion(g3, box_mask(g3, (0.6, 0.6, 0.6)); filter_radius = 0.2, projection = SubpixelProjection(8.0))
    @test length(d3.G) == 3
    rng3 = MersenneTwister(3)       # own stream: leaves the shared one (and later tests) untouched
    p3 = 0.2 .+ 0.6rand(rng3, length(d3))
    c3 = randn(rng3, ComplexF64, length(g3))
    @test check_gradient(
        p -> real(sum(c3 .* permittivity(d3, p))),
        design_vjp(d3, p3, c3),
        p3;
        rng = rng3,
        h = 1e-7,
        rtol = 1e-4,
    )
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
        _, gω̂ = source_pole(c.physics, ε0, ω, c.source)
        for w in (1.0, 1.0im)       # Re(w δω̂) checks both the real and the imaginary part
            f(ε) = real(w * source_pole(c.physics, ε, ω, c.source)[1])
            @test check_gradient(f, w .* gω̂, ε0; rng = rngp, h = 1e-7, rtol = 1e-5)
        end
    end
    for binary in (false, true)
        D == 1 && binary && continue     # binary needs a filtered design (2D case)
        cc = binary ? Uriel.Optimize._binary(c) : c
        @testset "PoleObjective binary=$binary" begin
            o = PoleObjective(cc)
            gp = zeros(length(p0))
            o(p0, gp)
            @test check_gradient(p -> o(p, zeros(length(p))), gp, p0; rng = rngp, h = 1e-6, rtol = 1e-5)
            # capped window W = Γt (no resonance near ω yet): W no longer moves with the pole
            oc = PoleObjective(cc)
            oc.Γt = abs(o.pole - ω) / 2
            gc = zeros(length(p0))
            oc(p0, gc)
            @test check_gradient(p -> oc(p, zeros(length(p))), gc, p0; rng = rngp, h = 1e-6, rtol = 1e-5)
            if !binary    # ∇δ, which the ridge and the retraction use
                o(p0, zeros(length(p0)))
                dδ = detuning_gradient(o)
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
                # with pixels at the bounds: tangent on the free pixels, held ones point outward
                pb = clamp.(2 .* rand(rngp, length(p0)) .- 0.5, 0, 1)
                g0 = randn(rngp, length(p0))
                gb = Uriel.Optimize._tangent!(copy(g0), dδ, pb)
                held = ((pb .<= 0) .& (gb .<= 0)) .| ((pb .>= 1) .& (gb .>= 0))
                @test abs(dot(gb .* .!held, dδ .* .!held)) <= 1e-10 * norm(gb) * norm(dδ)
                @test any(held) && any((pb .<= 0) .& .!held)   # both kinds of bound pixel occur
            end
        end
    end
    @testset "retract onto δ = 0" begin
        o = PoleObjective(c; pinned = true)
        # start from a design whose pole lies within its linewidth of ω
        r = optimize_gray(c, p0; maxeval = 300)
        q = retract(o, clamp.(r.p .+ 1e-3 .* randn(rngp, length(p0)), 0, 1); tol = 1e-6)
        n = o.factorizations
        g1 = zeros(length(q))
        f1 = o(q, g1)
        @test abs(real(o.pole) - ω) <= 1e-6 * abs(imag(o.pole))
        @test o.factorizations == n                  # the retraction's factorization is reused
        # a retraction from a point just evaluated reuses its factorization, and the reuse
        # leaves the objective a pure function of p, to round-off: repeating a call moves f by up to
        # 1e-13 and g by up to 1e-6 relative at Q = 7e8 (150 repeats), whether or not anything is reused
        @test retract(o, q; tol = 1e-6) == q && o.factorizations == n
        g2 = zeros(length(q))
        @test isapprox(o(q, g2), f1; atol = 1e-11) && isapprox(g2, g1; rtol = 1e-5) && o.factorizations == n
        # from a nearby point, one factorization: the first step uses an estimate, the result an exact solve
        z = retract(o, clamp.(q .+ 1e-4 .* randn(rngp, length(q)), 0, 1))
        @test o.factorizations == n + 1
        exact = PoleObjective(c)
        exact(z, zeros(length(z)))
        @test abs(real(exact.pole) - ω) <= 0.1 * abs(imag(exact.pole))
    end
    @testset "retract stays finite when every pixel that moves δ is held" begin
        g1 = Grid((3.0,); resolution = 20)
        d1 = DesignRegion(
            g1,
            box_mask(g1, (2.0,));
            ε_max = 6 + 1e-4im,
            filter_radius = 0.1,
            projection = TanhProjection(8.0),
        )
        c1 = CavityProblem(ScalarHelmholtz(g1; ω_pml = ω), d1, point_source(g1, center(g1)), ω)
        # away from interfaces ∂ε/∂p is exactly 0 at β = ∞, and so small at β = 1000 that its square underflows
        for β in (1000, Inf), width in 1:5
            sharp = Uriel.Optimize._sharpened(c1, β)
            p = [i <= width ? 0.9 : 0.1 for i in 1:length(d1)]
            @test all(isfinite, retract(PoleObjective(sharp), p))
            g = zeros(length(d1))
            PoleObjective(sharp; pinned = true)(p, g)
            @test all(isfinite, g)
        end
    end
    @testset "stage leave rule" begin
        rule = Uriel.Optimize._leave_rule
        grow(n) = exp(0.1n)
        r = rule()
        @test !any(r(1.0, n, false) for n in 1:50)                      # no resonance yet: stays
        r = rule()
        @test !any(r(grow(n), n, true) for n in 1:50)                    # steady progress: stays
        r = rule()
        @test !any(r(grow(min(n, 10)) * (n == 11 ? 1 : grow(max(n - 11, 0))), n, true) for n in 1:30)  # one rejected step
        r = rule()
        @test findfirst(n -> r(grow(min(n, 20)), n, true), 1:60) !== nothing     # stalled: leaves
        r = rule()
        @test findfirst(n -> r(grow(min(n, 20)), n, n == 1), 1:60) !== nothing   # one resonance is enough
    end
    @testset "optimize_gray leave, optimize_binary" begin
        r = optimize_gray(c, p0; maxeval = 300)
        rl = optimize_gray(c, p0; maxeval = 300, leave = (v, n, resonant) -> true)   # leaves on reaching the ridge
        @test rl.evaluations < r.evaluations && abs(rl.constraint) < 1 / rl.Q    # within the linewidth
        if D == 1       # unfiltered pixels: the binary map has no gradient
            @test_throws ArgumentError optimize_binary(c, p0)
        else
            b = optimize_binary(c, p0; maxeval = 300)
            @test 300 <= b.evaluations <= 320 && b.return_code == :MAXEVAL_REACHED   # may finish a retraction
            ρ = Uriel.Design.projected_density(Uriel.Optimize._binary(c).design, b.p)
            @test count(x -> 0 < x < 1, ρ) < length(ρ) / 2     # binary up to interface pixels
            @test b.value > 0 && abs(b.constraint) < 1e-3
        end
    end
end

# A physics that claims a general mass matrix
struct GeneralMass{P} <: AbstractResonanceProblem
    P::P
end
Uriel.Waves.parameter_length(g::GeneralMass) = parameter_length(g.P)
Uriel.Waves.stiffness(g::GeneralMass, ε) = stiffness(g.P, ε)
Uriel.Waves.mass(g::GeneralMass, ε) = mass(g.P, ε)
Uriel.Waves.stiffness_vjp(g::GeneralMass, a...) = Uriel.Waves.stiffness_vjp(g.P, a...)
Uriel.Waves.mass_vjp(g::GeneralMass, a...) = Uriel.Waves.mass_vjp(g.P, a...)

@testset "condensed objective = direct solves on the full grid" begin
    # Fixed and design-dependent stiffness, a vector field, a source outside the design, a
    # general mass matrix
    ω = 2π
    g = Grid((1.2, 1.2); resolution = 12, dpml = 0.4)
    g3 = Grid((0.7, 0.7, 0.7); resolution = 8, dpml = 0.25)      # no background mode near ω
    region(g, side; projection = TanhProjection(4.0)) =
        DesignRegion(g, box_mask(g, side); ε_max = 6 + 1e-3im, filter_radius = 0.15, projection)
    d, m3 = region(g, (0.6, 0.6)), Maxwell3D(g3; ω_pml = ω)
    elastic = Elasticity2D(g; ω_pml = ω, ν = 0.3, modulus = (e -> e, one), density = (e -> e, one))
    TM, b = ScalarHelmholtz(g; ω_pml = ω), point_source(g, center(g))
    cases = (
        "TM" => CavityProblem(TM, d, b, ω),
        "TM, source outside" => CavityProblem(TM, d, point_source(g, center(g) .+ (0.45, 0.0)), ω),
        "TM, general mass" => CavityProblem(GeneralMass(TM), d, b, ω),
        "TE" => CavityProblem(TEHelmholtz(g; ω_pml = ω), d, b, ω),
        "elastic" => CavityProblem(elastic, d, point_force(g, center(g), (1.0, 0.0)), ω),
        "Maxwell" => CavityProblem(m3, region(g3, (0.4, 0.4, 0.4)), dipole_source(m3, center(g3), 3), ω),
        "Maxwell, binary" => CavityProblem(
            m3,
            region(g3, (0.4, 0.4, 0.4); projection = SubpixelProjection(Inf)),
            dipole_source(m3, center(g3), 3),
            ω,
        ),
    )
    @testset "$name" for (name, c) in cases
        rng = MersenneTwister(5)
        p = 0.3 .+ 0.4rand(rng, length(c.design))
        q = condense(c)
        @test condense(q) === q
        @test system_size(q.condensed) < system_size(c.physics)
        ε = material(c.physics, c.design, p)
        R = system_matrix(q.condensed, ε, ω + 0.1im)
        @test norm(R - transpose(R)) <= 1e-12 * norm(R)
        width = PoleObjective(q).Γt
        pole(p) = source_pole(c.physics, material(c.physics, c.design, p), ω, c.source; c.near_field)[1]
        for Γt in (width, width / 3)
            function reference(p)
                ε, ωc = material(c.physics, c.design, p), ω + im * min(abs(pole(p) - ω), Γt)
                log(ldos_gradient(c.physics, ε, ωc, c.source; c.near_field)[1] / c.ldos_scale)
            end
            o = PoleObjective(q)
            o.Γt = Γt
            gp = zeros(length(p))
            @test o(p, gp) ≈ reference(p) atol = 1e-8
            @test o.pole ≈ pole(p) rtol = 1e-6
            @test check_gradient(reference, gp, p; rng, h = 1e-6, rtol = 1e-4)
        end
        # frequencies between the sample points of the exterior
        for t in (0.13, 0.62)
            ωc = ω + im * t * width
            @test ldos(q.condensed, ε, ωc, c.source[q.condensed.keep]) ≈ ldos(c.physics, ε, ωc, c.source) rtol = 1e-8
        end
    end
    @testset "pole estimate at a nearby design, $name" for (name, c) in (cases[1], cases[6])
        c = condense(c)
        q, b = c.condensed, c.source[c.condensed.keep]
        o = PoleObjective(c; pinned = true)
        p = fill(0.5, length(c.design))
        o(p, zeros(length(p)))
        ε = Uriel.Solve.material(c.physics, c.design, p .+ 0.05 .* randn(MersenneTwister(5), length(p)))
        exact = source_pole(q, ε, ω, b)
        @test system_matrix(q, ε, ω) * exact[3] ≈ exact[4]
        ω̂, gω̂ = Uriel.Solve._estimate_pole(o.near, q, ε, b; tol = 1e-12, most = 20)
        @test ω̂ ≈ exact[1] rtol = 1e-8
        @test gω̂ ≈ exact[2] rtol = 1e-4
        @test Uriel.Solve._estimate_pole(o.near, q, ε, b; most = 0) === nothing      # not settled: solve exactly
    end
    @testset "no pole estimate where the stiffness moves with the design" begin
        o = PoleObjective(last(cases[4]); pinned = true)
        o(fill(0.5, length(o.problem.design)), zeros(length(o.problem.design)))
        @test o.near === nothing
    end
    @testset "window field in the span of the pole's fields" begin
        c = last(cases[1])
        q = condense(c).condensed
        bk = c.source[q.keep]
        ε = permittivity(c.design, fill(0.5, length(c.design)))
        F = Uriel.Solve._factor(system_matrix(q, ε, ω))
        V = source_pole(q, ε, ω, bk; F)[3]
        for W in (1e-3, 1e-2)
            A = system_matrix(q, ε, ω + im * W)
            @test Uriel.Solve._solve_in_span(A, bk, V, F) ≈ A \ bk rtol = 1e-5
        end
        @test Uriel.Solve._solve_in_span(system_matrix(q, ε, ω + 2im), bk, V, F; most = 3) === nothing
    end
    @testset "Schur complement of the $backend backend" for backend in
                                                            unique((Uriel.Solve._umfpack, Uriel.Solve._FACTORIZE[]))
        A = system_matrix(TM, ones(ComplexF64, length(g)), ω)
        n = size(A, 1) - 20
        E, I = 1:n, (n + 1):size(A, 1)
        exact(A) = transpose(A[E, I]) * (lu(A[E, E]) \ Matrix(A[E, I]))
        Σ, old = Uriel.Solve._eliminated(backend, A, n)
        @test Σ ≈ exact(A) rtol = 1e-10
        A2 = system_matrix(TM, ones(ComplexF64, length(g)), ω + 0.3im)     # same pattern: the analysis is reused
        @test Uriel.Solve._eliminated(backend, A2, n, old)[1] ≈ exact(A2) rtol = 1e-10
        Uriel.Solve._discard(old)
    end
    @testset "sharp resonance outside the design: every unknown is kept" begin
        g = Grid(8.0; resolution = 30)
        x = coordinates(g)[1]
        εb = ComplexF64[xi < 5 ? fabry_perot_permittivity(5.0, xi) : 1.0 for xi in x]      # Q ≈ 4e7 at ω
        d = DesignRegion(g, [6 < xi < 7 for xi in x]; ε_max = 6, ε_background = εb)
        c = CavityProblem(g, d, point_source(g, (6.5,)), real(resonance(ScalarHelmholtz(g; ω_pml = ω), εb, ω).ω))
        q = @test_logs (:warn, r"sharp resonance") match_mode = :any condense(c)
        @test system_size(q.condensed) == system_size(c.physics)
        p = fill(0.4, length(d))
        o, gp = PoleObjective(q), zeros(length(p))
        ε = permittivity(d, p)
        ω̂ = source_pole(c.physics, ε, c.ω, c.source)[1]
        @test o(p, gp) ≈ log(ldos(c.physics, ε, c.ω + im * min(abs(ω̂ - c.ω), o.Γt), c.source) / c.ldos_scale) atol =
            1e-7
    end
end
