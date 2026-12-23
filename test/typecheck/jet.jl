# Static type analysis with JET: `make type`.
using JET, Test, Uriel
@testset "JET report_package" begin
    # report only problems in this package's own code (the keyword was renamed in JET 0.12)
    if pkgversion(JET) >= v"0.12"
        JET.test_package(Uriel; target_modules = (Uriel,))
    else
        JET.test_package(Uriel; target_defined_modules = true)
    end
end
