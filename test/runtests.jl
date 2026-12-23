using TopologyOptimizationHelper
# internal names the tests exercise directly
using TopologyOptimizationHelper.Grids: cell_volume, coordinates, nearest_index, pml_distance, pml_mask, symmetry_map
using TopologyOptimizationHelper.Waves:
    AbstractResonanceProblem,
    ScalarWave,
    edge_symmetry_map,
    expand_field,
    laplacian,
    mass,
    mass_vjp,
    parameter_length,
    stiffness,
    stiffness_vjp,
    system_matrix,
    system_size
using TopologyOptimizationHelper.Design: NoProjection, density_from_permittivity, design_vjp, threshold, transfer_design
using TopologyOptimizationHelper.Design.SSP: SubpixelProjection
using TopologyOptimizationHelper.Solve:
    SymmetryReduced, averaged_ldos, complex_frequency, ldos_gradient, source_pole, vacuum_ldos
using TopologyOptimizationHelper.Optimize: PoleObjective, condense, lbfgs_box, retract
using Test, LinearAlgebra, SparseArrays, Random

const TOH = TopologyOptimizationHelper
include("legacy_reference.jl")
include(joinpath(@__DIR__, "..", "examples", "fabry_perot.jl"))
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
