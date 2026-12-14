# 2D cavity around an embedded emitter: bandwidth continuation vs. the plain method.
#
#   julia --project=examples -t 4 examples/emitter_2d.jl      # MAXEVAL=…, RESOLUTION=…, STARTS=…
#
# The emitter sits at the centre of the design region. Maximizing the LDOS at Re ω₀ directly
# tends to stall in low-Q local optima. Maximizing the bandwidth-averaged LDOS with a broad
# window first, then narrowing it (`bandwidth_continuation`), finds Q ~ 10⁶ cavities from
# the same starts (see src/README.md for the measurements and when it does *not* help).

using TopologyOptimizationHelper, Random
maxeval = parse(Int, get(ENV, "MAXEVAL", "1500"))          # total per start, both methods
res = parse(Int, get(ENV, "RESOLUTION", "15"))
nstarts = parse(Int, get(ENV, "STARTS", "4"))

ω = 2π
grid = Grid((4.0, 4.0); resolution = res)
design = DesignRegion(
    grid,
    box_mask(grid, (3.0, 3.0));
    ε_max = 6,
    filter_radius = 0.1,
    projection = TanhProjection(8.0),
    symmetry = (:mirror_x, :mirror_y),         # the emitter is on both symmetry axes
)
problem = CavityProblem(grid, design, point_source(grid, center(grid)), ω)
starts = [0.4 .+ 0.2rand(MersenneTwister(s), length(design)) for s in 1:nstarts]

plain = optimize_multistart(problem, starts; maxeval)
stage = maxeval ÷ 6                            # 4 stages + a polish of 2 stages' worth
continued =
    fetch.([
        Threads.@spawn bandwidth_continuation(problem, p; stage_maxeval = stage, polish_maxeval = maxeval - 4stage)[end]
        for p in starts
    ])

for (k, (a, b)) in enumerate(zip(plain, continued))
    println("start $k  plain: ", a)
    println("         continuation: ", b)
end
best = argmax(r -> r.value, continued)
println("best: LDOS enhancement $(round(best.value; sigdigits = 3)), Q = $(round(best.Q; sigdigits = 3))")
