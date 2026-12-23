"""
The part of the grid being optimized: how the design variables `p` become the material `ε`
(filter, projection, interpolation) and how gradients come back. `ssp/` is the subpixel-smoothed
projection that makes exactly binary designs differentiable.
"""
module Design

using LinearAlgebra, SparseArrays
using ..Grids: Grid, symmetry_map

include("projection.jl")
include("ssp/SSP.jl")
using .SSP: SubpixelProjection, gradient_matrices
include("filter.jl")
include("region.jl")
include("transfer.jl")
include("references.jl")

export DesignRegion, TanhProjection, permittivity

end
