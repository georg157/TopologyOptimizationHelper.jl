using TopologyOptimizationHelper
using Test, LinearAlgebra, SparseArrays, Random

const TOH = TopologyOptimizationHelper

# central finite differences of a real f along random real directions vs. Re(g ⋅ δx)
function check_gradient(f, g, x; rng = MersenneTwister(1), h = 1e-6, rtol = 1e-5, directions = 3)
    all(1:directions) do _
        d = randn(rng, length(x))
        fd = (f(x .+ h .* d) - f(x .- h .* d)) / 2h
        an = real(sum(g .* d))
        isapprox(fd, an; rtol, atol = rtol * 1e-3 * (abs(fd) + abs(an) + eps()))
    end
end

@testset "TopologyOptimizationHelper" begin
    include("test_physics.jl")
    include("test_solve.jl")
    include("test_design.jl")
    include("test_optimize.jl")
    include("test_architecture.jl")
end
