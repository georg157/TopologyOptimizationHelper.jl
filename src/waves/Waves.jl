"""
The wave equations, one file each: given a material `ε` on the grid, the matrices of
`K(ε)u = ω²M(ε)u`. `interface.jl` says what a new wave type must define. Solves nothing.
"""
module Waves

using LinearAlgebra, SparseArrays
using ..Grids:
    Grid,
    nearest_index,
    _axis_pairs,
    _cartesian,
    _cell_width,
    _check_in_box,
    _cylindrical,
    _even,
    _from_wall,
    _last_links,
    _link_length,
    _n_links,
    _node_number,
    _point,
    _points,
    _neighbor,
    _rings,
    _coordinate_steps

include("interface.jl")
include("linear_matrix.jl")
include("pml.jl")
include("helmholtz.jl")     # E_z; scalar waves
include("scalar_wave.jl")   # H_z (TE) and acoustics
include("elasticity.jl")    # mechanical resonators
include("maxwell.jl")       # full-vector 3D
include("maxwell_cylindrical.jl")   # the same around an axis, on (r, z)

export ScalarHelmholtz, TEHelmholtz, AcousticHelmholtz, Elasticity2D, Maxwell3D
export dipole_source, point_force

end
