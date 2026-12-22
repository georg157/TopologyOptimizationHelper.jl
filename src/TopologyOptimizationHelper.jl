"""
    TopologyOptimizationHelper

Topology optimization of resonant cavities: maximize the local density of states (LDOS)
of a resonance at a target frequency, with adjoint gradients, filtering/projection and
pluggable physics.

See the README for a tour; the main entry points are [`Grid`](@ref),
[`ScalarHelmholtz`](@ref), [`DesignRegion`](@ref), [`CavityProblem`](@ref),
[`optimize_grey`](@ref) and [`optimize_binary`](@ref).
"""
module TopologyOptimizationHelper

using LinearAlgebra
using SparseArrays
using KrylovKit: eigsolve, linsolve, Arnoldi, GMRES
using ForwardDiff: ForwardDiff
using StaticArrays: SVector

include("grid.jl")
include("physics.jl")
include("elasticity.jl")
include("maxwell.jl")
include("design.jl")
include("solve.jl")
include("condense.jl")
include("evaluator.jl")
include("algorithms.jl")
include("pipeline.jl")
include("bounds.jl")
include("references.jl")

# grids & geometry
export Grid,
    coordinates,
    cell_volume,
    center,
    nearest_index,
    box_mask,
    ball_mask,
    annulus_mask,
    pml_mask,
    pml_distance,
    point_source
# physics interface
export AbstractResonanceProblem,
    ScalarHelmholtz,
    TEHelmholtz,
    ScalarWave,
    AcousticHelmholtz,
    Elasticity2D,
    point_force,
    Maxwell3D,
    dipole_source,
    edge_symmetry_map,
    signed_orbit_map,
    stiffness,
    mass,
    stiffness_vjp,
    mass_vjp,
    parameter_length,
    system_matrix,
    laplacian,
    pml_strength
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
    quality_factor,
    ShiftedSolver,
    solve
# optimization
export CavityProblem, condense, CavityResult, PrecisionLimitError, ldos_bound
# references
export fabry_perot_permittivity
export source_pole, PoleObjective, retract, lbfgs_box, optimize_grey, optimize_binary
export set_linear_solver!

# The solvers' BLAS work is level-1 (Krylov orthogonalization, n ~ 1e4–1e6): extra BLAS
# threads only add synchronization, up to 30× slower on a loaded machine (measured), and
# they would oversubscribe a threaded sparse factorization. Call `BLAS.set_num_threads`
# after loading the package to override.
__init__() = BLAS.set_num_threads(1)

end # module
