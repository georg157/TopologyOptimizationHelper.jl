using Uriel
# internal names the tests exercise directly
using Uriel.Grids: coordinates, nearest_index, pml_distance, symmetry_map
using Uriel.Waves:
    AbstractResonanceProblem,
    ScalarWave,
    expand_field,
    laplacian,
    mass,
    mass_vjp,
    parameter_length,
    stiffness,
    stiffness_vjp,
    system_matrix,
    system_size
using Uriel.Design: NoProjection, density_from_permittivity, design_vjp, surface_average, threshold
using Uriel.Design.SSP: SubpixelProjection
using Uriel.Solve:
    SymmetryReduced, averaged_ldos, complex_frequency, ldos_gradient, material, material_vjp, source_pole, vacuum_ldos
using Uriel.Optimize: PoleObjective, condense, lbfgs_box, retract
using Test, LinearAlgebra, SparseArrays, Random

include("legacy_reference.jl")
include(joinpath(@__DIR__, "..", "examples", "fabry_perot.jl"))
include("fd_utils.jl")

@testset "Uriel" begin
    @testset "grid" include("test_grid.jl")
    @testset "physics" include("test_physics.jl")
    @testset "design" include("test_design.jl")
    @testset "symmetry reduction" include("test_symmetry_reduction.jl")
    @testset "resonances" include("test_resonance.jl")
    @testset "against Meep" include("test_meep.jl")
    @testset "gradients" include("test_gradients.jl")
    @testset "solvers" include("test_solvers.jl")
    @testset "scalar wave physics" include("test_scalar_wave.jl")
    @testset "polar grids" include("test_polar.jl")
    @testset "cylindrical grids" include("test_cylindrical.jl")
    @testset "custom coordinates" include("test_coordinates.jl")
    @testset "fine box" include("test_fine_box.jl")
    @testset "elasticity" include("test_elasticity.jl")
    @testset "maxwell" include("test_maxwell.jl")
    @testset "optimization" include("test_optimize.jl")
    @testset "bounds" include("test_bounds.jl")
    @testset "architecture" include("test_architecture.jl")
    @testset "lint" include("test_quality.jl")
end
