"""
Finding the best design: the problem, the one number to maximize with its gradient
(`objective.jl`), and the search that maximizes it (`gray.jl`, `binary.jl`).
"""
module Optimize

using LinearAlgebra, SparseArrays
using ..Grids: Grid, pml_distance, symmetry_map
using ..Waves:
    AbstractResonanceProblem,
    ScalarHelmholtz,
    expand_field,
    mass_matrix_is_diagonal,
    system_matrix,
    system_size,
    parameter_length,
    _orbits,
    _source_nodes
using ..Design: AbstractProjection, DesignRegion, NoProjection, design_vjp, permittivity, with_projection
using ..Design.SSP: SubpixelProjection
using ..Solve:
    Condensed,
    Resonance,
    SymmetryReduced,
    ldos,
    ldos_gradient,
    quality_factor,
    resonance,
    source_pole,
    vacuum_ldos,
    _factor,
    _reduce_symmetric,
    _solve_in_span

include("problem.jl")
include("objective.jl")
include("ridge.jl")
include("lbfgs.jl")
include("result.jl")
include("gray.jl")
include("binary.jl")

export CavityProblem, CavityResult, optimize_gray, optimize_binary

end
