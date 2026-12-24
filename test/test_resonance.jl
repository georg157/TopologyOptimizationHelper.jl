# Compare shift-invert Arnoldi against a dense generalized eigensolve on a small problem.
g = Grid(2.0; resolution = 12)
ω = 2π
P = ScalarHelmholtz(g; ω_pml = ω)
x = coordinates(g)[1]
ε = ComplexF64[abs(xi - 1) < 0.4 ? 6.0 : 1.0 for xi in x]
λs = eigvals(Matrix(P.K), Matrix(mass(P, ε)))
ωs = sqrt.(λs)
r = resonance(P, ε, ω)
@test r.converged
@test r.ω ≈ ωs[argmin(abs.(λs .- ω^2))] rtol = 1e-9
@test norm(P.K * r.u - r.ω^2 * (mass(P, ε) * r.u)) < 1e-8 * norm(P.K * r.u)
@test imag(r.ω) < 0                                               # leaky, e^{-iωt}

# Fabry–Pérot reference cavity: very high Q near ω = 2π
gfp = Grid(5.0; resolution = 50)
Pfp = ScalarHelmholtz(gfp; ω_pml = ω)
εfp = ComplexF64[fabry_perot_permittivity(5.0, xi) for xi in coordinates(gfp)[1]]
rfp = resonance(Pfp, εfp, ω)
@test quality_factor(rfp) > 1e7
@test abs(real(rfp.ω) - ω) / ω < 0.02
