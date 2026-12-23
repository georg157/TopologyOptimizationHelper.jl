"""
    TopologyOptimizationHelper

Topology optimization of resonant cavities: maximize the local density of states (LDOS)
of a resonance at a target frequency, with adjoint gradients, filtering/projection and
pluggable physics.

See the README for a tour; the main entry points are [`Grid`](@ref),
[`ScalarHelmholtz`](@ref), [`DesignRegion`](@ref), [`CavityProblem`](@ref),
[`optimize_gray`](@ref) and [`optimize_binary`](@ref).
"""
module TopologyOptimizationHelper

using LinearAlgebra: BLAS

# One folder per layer, each a module whose first file lists what it uses and what it offers. A
# layer can only use the ones above it, so there are no cycles.
include("grid/Grids.jl")          # where: the simulation box
include("waves/Waves.jl")         # which wave: the equations
include("design/Design.jl")       # what changes: variables -> material
include("solve/Solve.jl")         # one structure -> LDOS, resonance, gradients
include("optimize/Optimize.jl")   # the best structure
include("bounds/Bounds.jl")       # the limit for any structure

using .Grids, .Waves, .Design, .Solve, .Optimize, .Bounds

# Exported: what a script needs. Everything else (the physics interface, filters, gradients and
# optimizer steps) is documented and reachable through its layer, e.g. `Solve.source_pole`.
# geometry and sources
export Grid, center, box_mask, ball_mask, annulus_mask, point_source, dipole_source, point_force
# physics
export ScalarHelmholtz, TEHelmholtz, AcousticHelmholtz, Elasticity2D, Maxwell3D
# designs
export DesignRegion, TanhProjection, permittivity
# problems, optimization and results
export CavityProblem, CavityResult, optimize_gray, optimize_binary
export ldos, resonance, quality_factor, ldos_bound, set_linear_solver!

# The solvers' BLAS work is level-1 (Krylov orthogonalization, n ~ 1e4–1e6): extra BLAS
# threads only add synchronization, up to 30× slower on a loaded machine (measured), and
# they would oversubscribe a threaded sparse factorization. Call `BLAS.set_num_threads`
# after loading the package to override.
__init__() = BLAS.set_num_threads(1)

end # module
