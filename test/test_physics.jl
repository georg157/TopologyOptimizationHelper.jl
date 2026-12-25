# --- discretization matches the published code exactly (1D) -----------------------------
L, res, ω = 5.0, 30, 2π
g = Grid(L; resolution = res, dpml = 0.5, Rpml = 1e-20)   # published PML
P = ScalarHelmholtz(g; ω_pml = ω, correct_wave_speed = false)
ε = 1 .+ 11rand(MersenneTwister(2), length(g))
A_old, x_old = LegacyReference.Maxwell1d(L, ε, ω; resolution = res)
@test system_matrix(P, ε, ω) ≈ A_old rtol = 1e-13
@test coordinates(g)[1] ≈ x_old

# --- 2D: the published PML strength was missing a dpml² factor; at dpml = 1 both agree ------
Lx, Ly = 2.0, 1.5
g2 = Grid((Lx, Ly); resolution = 10, dpml = 1.0, Rpml = 1e-20)   # published PML
P2 = ScalarHelmholtz(g2; ω_pml = ω, correct_wave_speed = false)
ε2 = 1 .+ 11rand(MersenneTwister(3), size(g2)...)          # [ix, iy]
A2_old, _, _ = LegacyReference.Maxwell2d(Lx, Ly, permutedims(ε2), ω; resolution = 10, dpml = 1.0)
# legacy ordering is y-fastest: permute rows/cols
perm = vec(permutedims(reshape(1:length(g2), size(g2))))   # new index of each legacy dof
A2_new = system_matrix(P2, vec(ε2), ω)
@test A2_new[perm, perm] ≈ A2_old rtol = 1e-13

# --- the wave-speed correction: same limit, reached sooner -------------------------------
# a source at the center of a slab, |x| < a, with ε = 12, against the exact answer. RMS error over
# 13 widths: at a single width either version's error can pass through zero
@testset "wave-speed correction" begin
    k₁ = sqrt(12) * ω
    function err(res, correct_wave_speed, a)
        s, ds = im / 2k₁ * cis(k₁ * a), -cis(k₁ * a) / 2         # outgoing wave of the source at x = a
        exact = 2ω * imag(im / 2k₁ + (im * ω * s - ds) / (-k₁ * sin(k₁ * a) - im * ω * cos(k₁ * a)))
        gs = Grid(2 * ceil(0.7res) / res; resolution = res, dpml = 1.0)
        Ps, h, c = ScalarHelmholtz(gs; ω_pml = ω, correct_wave_speed), gs.h[1], center(gs)[1]
        fill = clamp.((a .- abs.(coordinates(gs)[1] .- c)) ./ h .+ 0.5, 0, 1)
        bs = point_source(gs, center(gs))
        ldos(Ps, 1 .+ 11fill, ω, bs) / vacuum_ldos(Ps, ω, bs) / exact - 1
    end
    rms(res, correct_wave_speed) = sqrt(sum(a -> err(res, correct_wave_speed, a)^2, 0.30:0.01:0.42) / 13)
    @test rms(320, false) < 0.005 && rms(320, true) < 0.001      # both converge to the exact answer
    @test all(rms(res, true) < rms(res, false) / 4 for res in (32, 40, 64))
end

# --- complex symmetry (needed for the single-adjoint-solve gradients) ------------------
@test norm(P2.K - transpose(P2.K), Inf) < 1e-12 * norm(P2.K, Inf)

@testset "exact modes of a disc" begin
    # E_z ∝ J_m(√ε ω₀ r) cos mθ inside, H_m outside. x₀ = ω₀ a solves √ε J′_m/J_m(√ε x₀) = H′_m/H_m(x₀) for ε = 6. A five-point
    # solver written separately and Meep both have the uncorrected error, −1.4 % at this resolution.
    for x₀ in (3.0071530934696393 - 0.011844224992362788im, 3.4991698825713367 - 0.00527059539300012im)
        a = real(x₀) / ω
        gd = Grid((2a + 1, 2a + 1); resolution = 20, dpml = 1.0)
        o = ((1:16) .- 8.5) .* (gd.h[1] / 16)
        x = coordinates(gd)[1] .- center(gd)[1]
        ε = vec([1 + 5 * count(hypot(X + s, Y + t) < a for s in o, t in o) / 256 + 0im for X in x, Y in x])
        err(correct_wave_speed) =
            real(resonance(ScalarHelmholtz(gd; ω_pml = ω, correct_wave_speed), ε, x₀ / a).ω) / ω - 1
        @test abs(err(true)) < 0.005
        @test -0.016 < err(false) < -0.012
    end
end

# --- vacuum LDOS vs. continuum Green's functions ---------------------------------------
# Error is O(h²) dispersion + PML reflection: check it is small and shrinks on refinement.
b = point_source(g, center(g))
@test vacuum_ldos(P, ω, b) ≈ g.h[1] / 2ω rtol = 1e-2           # Im G₁(0) = 1/(2k)
err1d(res, dpml) = (gg = Grid(L; resolution = res, dpml);
abs(vacuum_ldos(ScalarHelmholtz(gg; ω_pml = ω), ω, point_source(gg, center(gg))) / (gg.h[1] / 2ω) - 1))
@test err1d(120, 1.0) < err1d(30, 0.5) / 4
g3 = Grid((3.0, 3.0); resolution = 20, dpml = 1.0)
P3 = ScalarHelmholtz(g3; ω_pml = ω)
b3 = point_source(g3, center(g3))
@test vacuum_ldos(P3, ω, b3) ≈ prod(g3.h) / 4 rtol = 3e-2      # Im G₂(0) = 1/4

# --- PML: LDOS insensitive to the domain size (weak spurious reflections) -------------
ldos_for(Ldom, res, dpml) = (gg = Grid(Ldom; resolution = res, dpml);
vacuum_ldos(ScalarHelmholtz(gg; ω_pml = ω), ω, point_source(gg, center(gg))))
@test ldos_for(9.0, 60, 1.0) ≈ ldos_for(5.0, 60, 1.0) rtol = 1e-3

@testset "a material of the wrong length is refused" for n in (length(g) - 1, length(g) + 1)
    @test_throws DimensionMismatch ldos(
        ScalarHelmholtz(g; ω_pml = 2π),
        ones(ComplexF64, n),
        2π,
        point_source(g, center(g)),
    )
end
