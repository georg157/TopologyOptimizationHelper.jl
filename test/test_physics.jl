# --- discretization matches the published code exactly (1D) -----------------------------
L, res, ω = 5.0, 30, 2π
g = Grid(L; resolution = res, dpml = 0.5, Rpml = 1e-20)   # published PML
P = ScalarHelmholtz(g; ω_pml = ω)
ε = 1 .+ 11rand(MersenneTwister(2), length(g))
A_old, x_old = LegacyReference.Maxwell1d(L, ε, ω; resolution = res)
@test system_matrix(P, ε, ω) ≈ A_old rtol = 1e-13
@test coordinates(g)[1] ≈ x_old

# --- 2D: the published PML strength was missing a dpml² factor; at dpml = 1 both agree ------
Lx, Ly = 2.0, 1.5
g2 = Grid((Lx, Ly); resolution = 10, dpml = 1.0, Rpml = 1e-20)   # published PML
P2 = ScalarHelmholtz(g2; ω_pml = ω)
ε2 = 1 .+ 11rand(MersenneTwister(3), size(g2)...)          # [ix, iy]
A2_old, _, _ = LegacyReference.Maxwell2d(Lx, Ly, permutedims(ε2), ω; resolution = 10, dpml = 1.0)
# legacy ordering is y-fastest: permute rows/cols
perm = vec(permutedims(reshape(1:length(g2), size(g2))))   # new index of each legacy dof
A2_new = system_matrix(P2, vec(ε2), ω)
@test A2_new[perm, perm] ≈ A2_old rtol = 1e-13

# --- complex symmetry (needed for the single-adjoint-solve gradients) ------------------
@test norm(P2.K - transpose(P2.K), Inf) < 1e-12 * norm(P2.K, Inf)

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
