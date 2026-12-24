"""
Answers for one given structure: the LDOS, the resonance and their gradients. Also the two ways to
solve a smaller problem with the same answers: `symmetry_reduced.jl` (symmetric fields only) and
`condense.jl` (only what the design touches).
"""
module Solve

using LinearAlgebra, SparseArrays
using ..Grids: _axis_pairs
using ..Waves:
    AbstractResonanceProblem,
    Elasticity2D,
    LinearMatrix,
    Maxwell3D,
    ScalarWave,
    _assemble,
    _diagonal_positions,
    _linear_stiffness_vjp,
    _matrices_uncached,
    _n_coefficients,
    _on_pattern,
    _stiffness_uncached
# the smaller problems are wave problems too: they add their own methods to these
import ..Waves:
    _bilinear_vjp,
    _coefficients_vjp,
    _compensated,
    _compensated_slope,
    _n_tensor_entries,
    _wave_speed_constant,
    _linear_mass,
    _linear_stiffness,
    _mass_coefficients,
    _mass_coefficients_vjp,
    _mass_map,
    _mass_vjp_product,
    _source_nodes,
    _stiffness_coefficients,
    expand_field,
    fixed_stiffness,
    mass,
    mass_diagonal,
    mass_matrix_is_diagonal,
    mass_vjp,
    parameter_length,
    stiffness,
    stiffness_vjp,
    system_matrix,
    system_size
using ..Design:
    DesignRegion,
    design_vjp,
    permittivity,
    surface_average,
    surface_average_elastic,
    surface_average_elastic_vjp,
    surface_average_vjp

include("linear_solver.jl")
include("ldos.jl")
include("pole.jl")
include("resonance.jl")
include("symmetry_reduced.jl")
include("material.jl")
include("restricted.jl")
include("condense.jl")
include("estimate.jl")
include("pardiso.jl")

export ldos, resonance, quality_factor, set_linear_solver!

end
