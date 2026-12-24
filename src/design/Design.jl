"""
The part of the grid being optimized: how the design variables `p` become the material `ε`
(filter, projection, interpolation) and how gradients come back. `ssp/` is the subpixel-smoothed
projection that makes exactly binary designs differentiable.
"""
module Design

using LinearAlgebra, SparseArrays
using ..Grids:
    center,
    Grid,
    coordinates,
    symmetry_map,
    _axis_pairs,
    _cartesian,
    _cell_width,
    _even,
    _last_links,
    _neighbor,
    _positions,
    _rings,
    _volume_factor

include("projection.jl")
include("ssp/SSP.jl")
using .SSP: SubpixelProjection, gradient_matrices
include("filter.jl")
include("region.jl")
include("surface_average.jl")

export DesignRegion, TanhProjection, permittivity

end
