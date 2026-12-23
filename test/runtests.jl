using TopologyOptimizationHelper
# internal names the tests exercise directly
using TopologyOptimizationHelper:
    AbstractResonanceProblem,
    NoProjection,
    PoleObjective,
    ScalarWave,
    SubpixelProjection,
    SymmetryReduced,
    averaged_ldos,
    cell_volume,
    complex_frequency,
    condense,
    coordinates,
    density_from_permittivity,
    design_vjp,
    edge_symmetry_map,
    expand_field,
    fabry_perot_permittivity,
    laplacian,
    lbfgs_box,
    ldos_gradient,
    mass,
    mass_vjp,
    nearest_index,
    parameter_length,
    pml_distance,
    pml_mask,
    retract,
    source_pole,
    stiffness,
    stiffness_vjp,
    symmetry_map,
    system_matrix,
    system_size,
    threshold,
    transfer_design,
    vacuum_ldos
using Test, LinearAlgebra, SparseArrays, Random

const TOH = TopologyOptimizationHelper
include("legacy_reference.jl")
include("fd_utils.jl")

@testset "TopologyOptimizationHelper" begin
    @testset "grid" include("test_grid.jl")
    @testset "physics" include("test_physics.jl")
    @testset "design" include("test_design.jl")
    @testset "symmetry reduction" include("test_symmetry_reduction.jl")
    @testset "resonances" include("test_resonance.jl")
    @testset "against Meep" include("test_meep.jl")
    @testset "gradients" include("test_gradients.jl")
    @testset "solvers" include("test_solvers.jl")
    @testset "scalar wave physics" include("test_scalar_wave.jl")
    @testset "elasticity" include("test_elasticity.jl")
    @testset "maxwell" include("test_maxwell.jl")
    @testset "optimization" include("test_optimize.jl")
    @testset "bounds" include("test_bounds.jl")
    @testset "architecture" include("test_architecture.jl")
    @testset "lint" include("test_quality.jl")
end
