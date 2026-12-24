"""
Subpixel-smoothed projection (after Hammond et al.): a pixel cut by the material interface takes the
average over its area, so a design stays differentiable at β = ∞, where it is exactly binary.
"""
module SSP

using LinearAlgebra, SparseArrays
using ...Grids: Grid, coordinates, _neighbor
using ...Design: AbstractProjection, threshold, _threshold′
import ...Design: _mean_and_excess, _project, uses_spatial_gradient

include("projection.jl")
include("gradient.jl")

end
