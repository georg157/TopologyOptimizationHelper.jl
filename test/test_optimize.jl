# The paper's optimizers on tiny problems: they run, improve the LDOS and return designs in
# the material bounds.
@testset "optimize (smoke)" begin
    ω = 2π
    L, res = 2.0, 15
    n = round(Int, (L + 1) * res)
    b = zeros(n)
    b[n ÷ 2] = 1
    quiet(f) = redirect_stdout(f, devnull)          # the optimizers @show every iteration
    LDOS_opt, ε_opt, vals, _ = quiet(() -> LDOS_Optimize(L, ones(n), ω, b; resolution = res, max_eval = 30))
    @test LDOS_opt >= vals[1]
    @test all(e -> 1 - 1e-12 <= real(e) <= 12 + 1e-12, ε_opt)
    r = quiet(() -> mod_LDOS_Optimize(L, ε_opt, ω, b, b; resolution = res, max_eval = 30))
    @test r[1] > 0
end
