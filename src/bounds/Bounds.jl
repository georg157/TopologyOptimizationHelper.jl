"""
How good could any design be? An upper limit on the LDOS over every structure that fits the design
region, to compare optimized designs with.
"""
module Bounds

using LinearAlgebra, SparseArrays
using ..Grids: symmetry_map
using ..Waves: ScalarHelmholtz, _compensated, _wave_speed_constant, system_matrix
using ..Design: DesignRegion, density_from_permittivity
using ..Solve: SymmetryReduced, complex_frequency
using ..Optimize: CavityProblem

include("dual.jl")
include("bound.jl")

export ldos_bound

end
