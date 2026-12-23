# Runs the code exactly as published (commit 8a0b588): `make published`.
using TopologyOptimizationHelper, Test
ω = 2π
L, res = 2.0, 15
n = round(Int, (L + 1) * res)
b = zeros(n)
b[n ÷ 2] = 1
quiet(f) = redirect_stdout(f, devnull)          # the optimizers @show every iteration
@testset "code as published" begin
    LDOS_opt, ε_opt, vals, _ = quiet(() -> LDOS_Optimize(L, ones(n), ω, b; resolution = res, max_eval = 30))
    @test LDOS_opt >= vals[1]
    r = quiet(() -> mod_LDOS_Optimize(L, ε_opt, ω, b, b; resolution = res, max_eval = 30))
    @test r[1] > 0
end
