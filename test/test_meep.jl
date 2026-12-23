# Against an independent code: the ring resonator of Meep's tutorial (n = 3.4, inner radius 1,
# width 1). Reference values from Meep 1.36 at resolution 40 (benchmark/meep_ring.py).
@testset "ring resonator: frequency and Q match Meep" begin
    n, r_in, r_out, L = 3.4, 1.0, 2.0, 12.0
    g = Grid((L, L); resolution = 20, dpml = 2.0)
    x = coordinates(g)[1] .- L / 2
    # each node takes the mean ε of its cell (8 × 8 samples)
    o = ((1:8) .- 4.5) .* (g.h[1] / 8)
    ε = [1 + (n^2 - 1) * sum(r_in <= hypot(X + a, Y + b) < r_out for a in o, b in o) / 64 for X in x, Y in x]
    physics = ScalarHelmholtz(g; ω_pml = 2π * 0.147)
    for (f, Q) in ((0.118184, 77.3), (0.147413, 344.2), (0.175746, 1637.3))
        r = resonance(physics, complex(vec(ε)), 2π * f)
        @test real(r.ω) / 2π ≈ f rtol = 1e-3
        @test quality_factor(r) ≈ Q rtol = 1e-2
    end
end
