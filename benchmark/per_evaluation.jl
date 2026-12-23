# Seconds per evaluation: the published code (objective + constraint) vs. this package (PoleObjective).
#
#   julia --project=benchmark benchmark/per_evaluation.jl            # RESOLUTIONS="20,40"
#
# The 2D problem is the paper's (4λ × 4λ, 3λ × 3λ design, ε ∈ [1, 6]). For the published code, one
# evaluation of `mod_LDOS_Optimize2d` = its objective + its constraint at the same point,
# exactly what NLopt calls per iteration; for the new code, one call of `PoleObjective`
# (value and gradient, one factorization, no eigensolve).

using TopologyOptimizationHelper, LinearAlgebra, SparseArrays, KrylovKit, Printf
using TopologyOptimizationHelper.Optimize: PoleObjective
include(joinpath(@__DIR__, "legacy.jl"))
med(f; n = 5) = (f(); sort([@elapsed(f()) for _ in 1:n])[n ÷ 2 + 1])

# the published mod-LDOS objective + frequency constraint at one point (bodies copied from
# Legacy.mod_LDOS_Optimize2d / Legacy.Eigengradient, which are closures there)
function legacy_eval(D², ε, ω, b, x₀)
    E = spdiagm(ε)
    A = D² - ω^2 .* E
    LU = lu(spdiagm(1 ./ ε) * A)
    vals, vecs, _ = eigsolve(z -> LU \ z, x₀, 1, :LM, Arnoldi())
    ω₀, u₀ = sqrt(1 / vals[1] + ω^2), vecs[1]
    v = (D² - real(ω₀)^2 .* E) \ b
    LDOS = -imag(v' * b)
    g = -imag.(real(ω₀)^2 .* conj.(v) .^ 2)
    ω₀c, ∂ω = Legacy.Eigengradient(A, ε, ω, x₀)      # constraint: second LU + Arnoldi
    LDOS, g, ω₀c, ∂ω
end

ω = 2π
println("threads: ", Threads.nthreads(), "   BLAS threads: ", BLAS.get_num_threads())
@printf("%5s %8s %10s %12s %12s %9s\n", "res", "N", "design", "published s", "new s", "speedup")
for res in parse.(Int, split(get(ENV, "RESOLUTIONS", "20,40"), ","))
    g = Grid((4.0, 4.0); resolution = res)
    d = DesignRegion(g, box_mask(g, (3.0, 3.0)); ε_min = 1, ε_max = 6 + 1e-4im)
    b = point_source(g, center(g) .+ (0.0, -1.7))
    c = CavityProblem(g, d, b, ω)
    p = 0.3 .+ 0.4 .* rand(length(d))
    ε = permittivity(d, p)
    D² = c.physics.K
    t_old = med(() -> legacy_eval(D², ε, ω, b, b))
    o, gp = PoleObjective(c), zeros(length(p))
    t_new = med(() -> o(p .+ 1e-9 .* rand(length(p)), gp))
    @printf("%5d %8d %10d %12.4f %12.4f %8.1fx\n", res, length(g), length(d), t_old, t_new, t_old / t_new)
end
