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

using LinearAlgebra
using SparseArrays

include("grid.jl")
include("physics.jl")
include("symmetry.jl")
include("scalar_wave.jl")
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

# Exported: what a script needs. Everything else (the physics interface, filters, gradients and
# optimizer steps) is documented and reachable as `TopologyOptimizationHelper.name`.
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
