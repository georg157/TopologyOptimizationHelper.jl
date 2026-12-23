# Static type analysis with JET: `make type`.
using JET, Test, TopologyOptimizationHelper
@testset "JET report_package" begin
    # report only problems in this package's own code (the keyword was renamed in JET 0.12)
    if pkgversion(JET) >= v"0.12"
        JET.test_package(TopologyOptimizationHelper; target_modules = (TopologyOptimizationHelper,))
    else
        JET.test_package(TopologyOptimizationHelper; target_defined_modules = true)
    end
end
