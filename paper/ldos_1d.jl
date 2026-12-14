# Paper figure: TODO(fig #) — 1D optimized cavities vs. the Fabry–Pérot reference
# (LDOS at ω, then LDOS at Re ω₀). Reproduces base_1d_results.ipynb at tag paper-v1.
#
#   julia --project=paper paper/ldos_1d.jl        # writes paper/results/ldos_1d_*.csv
#
# Cite: Optics Express 34(5), 7629 — https://opg.optica.org/oe/fulltext.cfm?uri=oe-34-5-7629

using TopologyOptimizationHelper, DelimitedFiles
out = mkpath(joinpath(@__DIR__, "results"))
L, res, ω = 5.0, 50, 2π
grid = Grid(L; resolution = res)
design = DesignRegion(grid, box_mask(grid, L); ε_min = 1, ε_max = 12)
src = point_source(grid, center(grid))
prob = CavityProblem(grid, design, src, ω)
x = coordinates(grid)[1]

init = optimize_cavity(
    prob,
    zeros(length(design));
    objective = :fixed_frequency_ldos,
    constraint = :none,
    algorithm = :CCSAQ,
    logscale = false,
    maxeval = 200,
)
plain = optimize_cavity(
    prob,
    init.p;
    objective = :fixed_frequency_ldos,
    constraint = :none,
    algorithm = :CCSAQ,
    logscale = false,
    maxeval = 1000,
)
paper = optimize_cavity(
    prob,
    init.p;
    constraint = :above,
    algorithm = :CCSAQ,
    mode = :nearest,
    logscale = false,
    maxeval = 1000,
)
eq = optimize_cavity(prob, init.p; constraint = :equality, maxeval = 1000)
ε_fp = ComplexF64[fabry_perot_permittivity(L, xi) for xi in x]

writedlm(
    joinpath(out, "ldos_1d_eps.csv"),
    hcat(x, real.(vec(init.ε)), real.(vec(plain.ε)), real.(vec(paper.ε)), real.(vec(eq.ε)), real.(ε_fp)),
    ',',
)
for (name, r) in (("ldos", plain), ("mod_ldos_ineq", paper), ("mod_ldos_eq", eq))
    writedlm(
        joinpath(out, "ldos_1d_history_$name.csv"),
        hcat(r.history.value, real.(r.history.ω₀), imag.(r.history.ω₀)),
        ',',
    )
    println(rpad(name, 16), r)
end
