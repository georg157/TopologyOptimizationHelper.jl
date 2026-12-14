# Symmetry reduction must be exact: LDOS, resonances, gradients and optimization results of
# the reduced problem equal those of the full grid.

@testset "symmetry reduction ($sym)" for (sym, src) in (
    ((:mirror_x, :mirror_y), (0.0, 0.0)),
    ((:mirror_x,), (0.0, -0.6)),
    ((:c4,), (0.0, 0.0)),
)
    g = Grid((2.0, 2.0); resolution = 13)   # odd node count: the centre is a node
    d = DesignRegion(
        g,
        box_mask(g, (1.4, 1.4));
        ε_max = 6 + 0.01im,
        filter_radius = 0.15,
        projection = TanhProjection(4.0),
        symmetry = sym,
    )
    b = point_source(g, center(g) .+ src)
    ω = 2π
    cr = CavityProblem(g, d, b, ω)
    cf = CavityProblem(g, d, b, ω; symmetry_reduction = false)
    @test cr.physics isa SymmetryReduced
    @test cf.physics isa ScalarHelmholtz
    @test system_size(cr.physics) < system_size(cf.physics) / (length(sym) == 1 ? 1.9 : 3.5)   # orbits on the axes count once
    @test cr.ldos_scale ≈ cf.ldos_scale rtol = 1e-12
    p = 0.3 .+ 0.4rand(MersenneTwister(4), length(d))
    ε = vec(permittivity(d, p))
    @test ldos(cr.physics, ε, ω, cr.source) ≈ ldos(cf.physics, ε, ω, cf.source) rtol = 1e-10
    K = stiffness(cr.physics, ε)
    @test norm(K - transpose(K)) <= 1e-14 * norm(K)                       # still complex symmetric
    # the reduced resonance is a resonance of the full problem
    r = resonance(cr.physics, ε, ω; x0 = cr.source)
    u = expand_field(cr.physics, r.u)
    @test norm(cf.physics.K * u - r.ω^2 * (ε .* u)) <= 1e-7 * norm(cf.physics.K * u)
    # On the full grid the eigenvalue nearest ω may belong to another symmetry class (which
    # the source cannot excite); track the reduced problem's mode there instead.
    for objective in (:resonant_ldos, :fixed_frequency_ldos, :modal_ldos)
        er = evaluate!(CavityEvaluator(cr; objective, mode = :nearest), p)
        ef = evaluate!(
            CavityEvaluator(cf; objective, mode = :overlap, u0 = er.resonance.u |> x -> expand_field(cr.physics, x)),
            p,
        )
        @test er.resonance.ω ≈ ef.resonance.ω rtol = 1e-9
        @test er.value ≈ ef.value rtol = 1e-6
        @test er.objective_gradient ≈ ef.objective_gradient rtol = 1e-5
        @test er.constraint ≈ ef.constraint atol = 1e-10
    end
    # gradients of the reduced problem against finite differences
    ev = CavityEvaluator(cr; mode = :nearest, logscale = true)
    f(x) = evaluate!(ev, x).objective
    @test check_gradient(f, evaluate!(ev, p).objective_gradient, p; rng = MersenneTwister(5))
    # result fields come back on the full grid; the bound delegates to the full grid
    res = optimize_cavity(cr, p; maxeval = 20, mode = :nearest)
    @test length(res.resonance.u) == length(g)
    @test ldos_bound(cr; q_bandwidth = 30)[1] ≈ ldos_bound(cf; q_bandwidth = 30)[1] rtol = 1e-8
end

@testset "no reduction when the source or background breaks the symmetry" begin
    g = Grid((2.0, 2.0); resolution = 13)   # odd node count: the centre is a node
    d = DesignRegion(g, box_mask(g, (1.4, 1.4)); symmetry = (:mirror_x, :mirror_y))
    @test CavityProblem(g, d, point_source(g, center(g) .+ (0.3, 0.0)), 2π).physics isa ScalarHelmholtz
    bg = ones(size(g))
    bg[1, :] .= 2                                                        # asymmetric background
    d2 = DesignRegion(g, box_mask(g, (1.4, 1.4)); ε_background = bg, symmetry = (:mirror_x,))
    @test CavityProblem(g, d2, point_source(g, center(g)), 2π).physics isa ScalarHelmholtz
end
