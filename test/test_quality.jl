# Lint: Aqua checks method ambiguities, unbound type parameters, undefined exports,
# stale dependencies, compat bounds and type piracy.
using Aqua
Aqua.test_all(TopologyOptimizationHelper)

# Typecheck: JET lives in its own environment (test/typecheck) because each JET release
# supports only specific Julia versions. Run it here too when it is importable.
if Base.find_package("JET") !== nothing
    @testset "JET (static type analysis)" include(joinpath(@__DIR__, "typecheck", "jet.jl"))
end
