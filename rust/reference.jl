# Writes tests/reference.txt, the values of Uriel.jl that the tests compare with:
#     julia --project=. rust/reference.jl
using Uriel
using Uriel.Grids: coordinates
using Uriel.Solve: ldos_gradient

ω = 2π
grid = Grid((1.5, 1.0); resolution = 12)
xs, ys = coordinates(grid)
inside = box_mask(grid, (0.9, 0.5))
ε = vec([
    inside[i, j] ? 1 + 2.5 * (1 + sin(7xs[i]) * cos(5ys[j])) + 0.01im : 1.0 + 0im for i in eachindex(xs),
    j in eachindex(ys)
])
b1 = point_source(grid, (0.6, 0.4))
b2 = b1 .+ 0.5im .* point_source(grid, (0.9, 0.7))
physics = ScalarHelmholtz(grid; ω_pml = ω)

open(joinpath(@__DIR__, "tests", "reference.txt"), "w") do io
    for (name, w, b) in (("real", ω, b1), ("complex", ω * (1 + 0.025im), b2))
        L, g, dω, dW = ldos_gradient(physics, ε, w, b)
        println(io, name, " ", L, " ", dω, " ", dW)
        foreach(z -> println(io, real(z), " ", imag(z)), g)
    end
end
