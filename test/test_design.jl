g = Grid((2.0, 2.0); resolution = 10)
mask = box_mask(g, (1.0, 0.8))
d = DesignRegion(g, mask; ε_max = 12 + 0.1im, filter_radius = 0.25)
n = length(d)
@test n == count(mask)
@test all(sum(d.W; dims = 2) .≈ 1)                                # partition of unity
@test all(d.W .>= 0)

# no wrap-around: a node on the left edge of the mask only sees nodes near it
idx = d.indices
cart = CartesianIndices(size(g))
leftmost = argmin([cart[i][1] for i in idx])
nbrs = findall(!iszero, d.W[leftmost, :])
@test maximum(abs(cart[idx[j]][1] - cart[idx[leftmost]][1]) for j in nbrs) <= 3

p = rand(MersenneTwister(4), n)
ε = permittivity(d, p)
@test all(ε[.!vec(mask)] .== 1)
@test all(real.(ε[vec(mask)]) .>= 1 - 1e-12) && all(real.(ε[vec(mask)]) .<= 12 + 1e-12)

dnf = DesignRegion(g, mask)
@test density_from_permittivity(dnf, permittivity(dnf, p)) ≈ p

# fixed background structure survives
bg = ones(size(g));
bg[1:3, :] .= 4;
d2 = DesignRegion(g, mask; ε_background = bg)
@test all(permittivity(d2, p)[vec(bg .== 4) .& .!vec(mask)] .== 4)

@test threshold(0.7, Inf, 0.5) == 1 && threshold(0.3, Inf, 0.5) == 0
@test threshold(0.5, 8.0, 0.5) ≈ 0.5
@test_throws DimensionMismatch DesignRegion(g, trues(3, 3))
@test_throws ArgumentError DesignRegion(g, falses(size(g)))

# --- symmetry ---------------------------------------------------------------------------
gs = Grid((1.6, 1.6); resolution = 10)
ms = box_mask(gs, (1.0, 1.0))
nd = count(ms)
rot(A) = reverse(permutedims(A); dims = 1)          # 90° rotation of the index grid
for (sym, ops) in (
    ((:mirror_x,), [A -> reverse(A; dims = 1)]),
    ((:mirror_x, :mirror_y), [A -> reverse(A; dims = 1), A -> reverse(A; dims = 2)]),
    ((:c2,), [A -> reverse(A)]),
    ((:c4,), [rot]),
)
    dsym = DesignRegion(gs, ms; symmetry = sym, filter_radius = 0.2, projection = TanhProjection(4.0))
    S = symmetry_map(gs, ms, sym)
    @test size(S, 1) == nd && all(sum(S; dims = 2) .== 1)       # each node in exactly one orbit
    @test length(dsym) == size(S, 2) < nd
    εs = reshape(permittivity(dsym, rand(MersenneTwister(2), length(dsym))), size(gs))
    @test all(op -> op(εs) ≈ εs, ops)
    q = rand(MersenneTwister(3), length(dsym))
    dn = DesignRegion(gs, ms; symmetry = sym)
    @test density_from_permittivity(dn, permittivity(dn, q)) ≈ q
end
@test length(DesignRegion(gs, ms; symmetry = :c4)) < length(DesignRegion(gs, ms; symmetry = :c2))
g1 = Grid(3.0; resolution = 20)
d1 = DesignRegion(g1, box_mask(g1, 2.0); symmetry = :mirror)
@test length(d1) == cld(count(box_mask(g1, 2.0)), 2)
ε1 = permittivity(d1, rand(MersenneTwister(5), length(d1)))
@test ε1 ≈ reverse(ε1)
# asymmetric mask and bad symmetry names are rejected
off = box_mask(gs, (0.6, 0.6); center = center(gs) .+ (0.2, 0.0))
@test_throws ArgumentError DesignRegion(gs, off; symmetry = :mirror_x)
@test DesignRegion(gs, off; symmetry = :mirror_y) isa DesignRegion
@test_throws ArgumentError DesignRegion(gs, ms; symmetry = :mirror_z)
@test_throws ArgumentError DesignRegion(g1, box_mask(g1, 2.0); symmetry = :c4)
@test_throws ArgumentError DesignRegion(
    Grid((2.0, 1.0); resolution = 10),
    trues(size(Grid((2.0, 1.0); resolution = 10)));
    symmetry = :c4,
)

# --- fixed regions and annulus ----------------------------------------------------------
core = ball_mask(gs, 0.15)
gap = annulus_mask(gs, 0.15, 0.25)
@test !any(core .& gap) && any(gap)
@test annulus_mask(gs, 0, 0.25) == ball_mask(gs, 0.25)
df = DesignRegion(gs, ms; ε_max = 9, fixed_solid = core, fixed_void = gap, symmetry = :c4)
@test count(df.mask) == nd - count(core) - count(gap)
εf = permittivity(df, rand(MersenneTwister(6), length(df)))
@test all(εf[vec(core)] .== 9) && all(εf[vec(gap)] .== 1)

# one pixel per orbit gives the same as the filter on every pixel
let g = Grid((1.0, 1.0, 1.0); resolution = 12), P = TanhProjection(8.0)
    ds = DesignRegion(g, box_mask(g, (0.8, 0.8, 0.8)); filter_radius = 0.2, projection = P, symmetry = (:c4, :mirror_z))
    df = DesignRegion(g, box_mask(g, (0.8, 0.8, 0.8)); filter_radius = 0.2, projection = P)
    ps, gε = rand(MersenneTwister(5), length(ds)), randn(MersenneTwister(6), ComplexF64, length(g))
    @test permittivity(ds, ps) ≈ permittivity(df, ds.S * ps) rtol = 1e-13
    @test design_vjp(ds, ps, gε) ≈ ds.S' * design_vjp(df, ds.S * ps, gε) rtol = 1e-12
end

# a design remembers its averages for the last p: a p changed in place, and other wave equations, must not get old ones
let g = Grid((1.0, 1.0); resolution = 12), ω = 2π, moduli = (x -> 0.1 + 0.9x, x -> 0.9 + 0 * x)
    new() =
        DesignRegion(g, box_mask(g, (0.6, 0.6)); ε_max = 6, filter_radius = 0.2, projection = SubpixelProjection(8.0))
    d, p = new(), rand(MersenneTwister(7), length(new()))
    waves = (
        TEHelmholtz(g; ω_pml = ω),
        AcousticHelmholtz(g; ω_pml = ω, ρ_solid = 3, κ_solid = 2),
        Elasticity2D(g; ω_pml = ω, modulus = moduli, density = moduli),
        ScalarHelmholtz(g; ω_pml = ω),
    )
    for w in (waves..., waves...)
        p .= 1 .- p
        ε = Uriel.Solve.material(w, d, p)
        @test ε == Uriel.Solve.material(w, new(), p)
        @test Uriel.Solve.material_vjp(w, d, p, ε) == Uriel.Solve.material_vjp(w, new(), p, ε)
    end
end
