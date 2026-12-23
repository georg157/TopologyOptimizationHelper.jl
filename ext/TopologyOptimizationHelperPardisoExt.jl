# Julia loads this module when Pardiso is imported, and looks for it only in `ext/`.
# The solver itself is in src/solve/pardiso.jl.
module TopologyOptimizationHelperPardisoExt

include("../src/solve/pardiso.jl")

end
