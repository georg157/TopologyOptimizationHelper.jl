# Static type analysis with JET. Standalone usage (from the repository root):
#     julia --project=test/typecheck -e 'using Pkg; Pkg.develop(path="."); Pkg.instantiate()'
#     julia --project=test/typecheck test/typecheck/jet.jl
using JET, Test, TopologyOptimizationHelper
@testset "JET report_package" begin
    JET.test_package(TopologyOptimizationHelper; target_defined_modules = true)
end
