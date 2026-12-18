"""
    TopologyOptimizationHelper

Topology optimization of resonant cavities: maximize the local density of states (LDOS)
or quality factor of a resonance while constraining its frequency, with adjoint gradients,
mode tracking, filtering/projection, and pluggable physics.

See the README for a tour; the main entry points are [`Grid`](@ref),
[`ScalarHelmholtz`](@ref), [`DesignRegion`](@ref), [`CavityProblem`](@ref) and
[`optimize_cavity`](@ref).
"""
module TopologyOptimizationHelper

using LinearAlgebra
using SparseArrays
using KrylovKit: eigsolve, linsolve, Arnoldi, GMRES
using NLopt: NLopt, Opt, equality_constraint!, inequality_constraint!
using ForwardDiff: ForwardDiff
using StaticArrays: SVector

include("grid.jl")
include("physics.jl")
include("design.jl")
include("solve.jl")
include("evaluator.jl")
include("algorithms.jl")
include("pipeline.jl")
include("bounds.jl")
include("references.jl")

# grids & geometry
export Grid, coordinates, cell_volume, center, nearest_index, box_mask, ball_mask, annulus_mask, pml_mask, point_source
# physics interface
export AbstractResonanceProblem,
    ScalarHelmholtz, stiffness, mass, stiffness_vjp, mass_vjp, parameter_length, system_matrix, laplacian, pml_strength
export SymmetryReduced, system_size, expand_field
# design parameterization
export DesignRegion,
    NoProjection,
    TanhProjection,
    SubpixelProjection,
    with_projection,
    permittivity,
    design_vjp,
    filtered_density,
    projected_density,
    density_from_permittivity,
    transfer_design,
    conic_filter_matrix,
    symmetry_map,
    gradient_matrices,
    threshold
# solves & sensitivities
export ldos,
    vacuum_ldos,
    averaged_ldos,
    complex_frequency,
    ldos_gradient,
    Resonance,
    resonance,
    resonance_gradient,
    modal_ldos,
    modal_ldos_gradient,
    refine_resonance,
    quality_factor,
    ShiftedSolver,
    solve
# optimization
export CavityProblem,
    CavityEvaluator,
    CavityResult,
    Evaluation,
    evaluate!,
    set_reference!,
    optimize_cavity,
    successive_refinement,
    bandwidth_continuation,
    ldos_bound,
    optimize_multistart
# references
export fabry_perot_permittivity
export source_pole, PoleObjective, retract, lbfgs_box, optimize_grey, optimize_binary
export set_linear_solver!

end # module
