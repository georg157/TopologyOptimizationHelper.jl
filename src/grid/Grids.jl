"""
The simulation box: its nodes and absorbing boundary, masks that pick out nodes, point sources, and
the box's symmetries. Knows nothing about waves or materials.
"""
module Grids

using LinearAlgebra, SparseArrays

include("grid.jl")
include("coordinates.jl")
include("masks.jl")
include("sources.jl")
include("symmetry.jl")

export Grid,
    PolarGrid, RadialGrid, CylindricalGrid, center, box_mask, ball_mask, annulus_mask, cylinder_mask, point_source

end
