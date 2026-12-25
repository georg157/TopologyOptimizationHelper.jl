"""
Finding the best design: the problem, the one number to maximize with its gradient
(`objective.jl`), and the search that maximizes it (`gray.jl`, `binary.jl`).
"""
module Optimize

using LinearAlgebra, SparseArrays
using ..Grids: Grid, pml_distance, signed_orbit_map, _contains, _extent, _images, _points, _products, _symmetry_matrix
using ..Waves:
    AbstractResonanceProblem,
    ScalarHelmholtz,
    expand_field,
    system_matrix,
    system_size,
    parameter_length,
    _unknowns,
    _source_nodes
using ..Design: AbstractProjection, DesignRegion, NoProjection, permittivity, with_projection
using ..Design.SSP: SubpixelProjection
using ..Solve:
    Condensed,
    Resonance,
    SymmetryReduced,
    _can_be_reduced,
    _bilinear_mass,
    near_field,
    ldos,
    ldos_gradient,
    material,
    material_vjp,
    quality_factor,
    resonance,
    source_pole,
    _estimate_pole,
    _factor,
    _nearby,
    _reduce_symmetric,
    _solve_in_span,
    Nearby,
    _vacuum

include("problem.jl")
include("objective.jl")
include("ridge.jl")
include("lbfgs.jl")
include("result.jl")
include("gray.jl")
include("binary.jl")

export CavityProblem, CavityResult, optimize_gray, optimize_binary

end
