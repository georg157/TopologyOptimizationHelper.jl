# Time of one LDOS and gradient evaluation, on a fixed sequence of structures:
#     julia --project=. rust/bench/ldos.jl SOLVER THREADS RESOLUTION...      SOLVER: umfpack or pardiso
using Uriel, Printf
using Uriel.Grids: coordinates
using Uriel.Solve: _FACTORIZE, ldos_gradient
using Uriel.Waves: system_matrix

solver, threads = Symbol(ARGS[1]), parse(Int, ARGS[2])
set_linear_solver!(solver; threads)
ω = 2π

function run(resolution)
    grid = Grid((4.0, 4.0); resolution)
    physics = ScalarHelmholtz(grid; ω_pml = ω)
    b = point_source(grid, (2.0, 0.3))
    xs, ys = coordinates(grid)
    ε(k) = vec([
        abs(x - 2) < 1.5 && abs(y - 2) < 1.5 ? 1 + 2.5 * (1 + sin(7x + 0.1k) * cos(5y)) + 1e-4im : 1.0 + 0im for
        x in xs, y in ys
    ])
    F, times, L = nothing, Float64[], 0.0
    for k in 0:10
        εk = ε(k)
        t = @elapsed begin
            F = _FACTORIZE[](system_matrix(physics, εk, ω), F)      # reuses the symbolic analysis
            L, = ldos_gradient(physics, εk, ω, b; F)
        end
        k > 0 && push!(times, 1000t)
    end
    length(grid), sort(times)[6], L
end

run(10)                                                             # compiles
for resolution in parse.(Float64, ARGS[3:end])
    nodes, ms, L = run(resolution)
    @printf("Julia %s, %d threads, %d nodes: %.0f ms, LDOS %.12g\n", solver, threads, nodes, ms, L)
end
