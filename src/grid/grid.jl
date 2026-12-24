# Finite-difference grids: Cartesian with a PML on every side, polar, radial and cylindrical. coordinates.jl has those of the user's choice.
#
# Cartesian layout: the computational box [0, L + 2dpml] along each axis has homogeneous
# Dirichlet walls at both ends and `n` interior nodes, n = round((L + 2dpml) * resolution),
# spacing h = (L + 2dpml) / (n + 1). Coordinates are reported shifted by -dpml, so the
# physical (non-PML) region is roughly [0, L]. This matches the discretization of the
# published paper code exactly, so results stay comparable.
#
# Multi-dimensional fields are stored as plain Julia arrays of size `size(grid)`
# (x fastest), and flattened with `vec` for the sparse linear algebra.

# PML defaults, measured: Rpml = 1e-8 reflects less than a steeper 1e-20 at every resolution (finite differences
# reflect the steeper grading). Amplitude reflection at dpml = 0.5: 1.5e-3 at resolution 10, 4e-5 at 20. A thinner
# dpml = 0.3 reflects more (7e-4 at 20) but gave the LDOS and Q of an optimized 2D cavity (Q 7×10⁴, resolution 30) to
# 0.05%, with 15% fewer nodes (about 35% in 3D): a fair choice for large runs at resolution ≥ 20.
"""
    Grid(L; resolution=20, dpml=0.5, Rpml=1e-8)
    Grid((Lx, Ly); resolution=20, dpml=0.5, Rpml=1e-8)
    Grid((Lx, Ly, Lz); resolution=20, dpml=0.5, Rpml=1e-8)
    Grid(L; fine_box, coarsening=2, resolution=20, dpml=0.5, Rpml=1e-8)

Cartesian grid in 1D, 2D or 3D, surrounded by a perfectly matched layer (PML). It is uniform unless `fine_box` is given.

- `L`, `Lx`, `Ly`, `Lz`: size of the domain without the PML. With `ω = 2π`, lengths are in vacuum wavelengths.
- `resolution`: nodes per unit length.
- `dpml`: thickness of the PML on every side.
- `Rpml`: round-trip power reflection the PML is designed for, at normal incidence.
- `fine_box`: size of a box around the center, a number or one length per axis. Inside, the nodes are those of the uniform grid.
  Outside, in the air and the PML, the spacing grows by 20% per node until it is `coarsening` times as large. The design must lie
  inside. Keep `resolution / coarsening` at 8 or more per wavelength. As on a [`PolarGrid`](@ref), solutions hold `√V u` instead of the
  field `u`, with `V` the volume of a node's cell relative to those in the box.
"""
struct Grid{N}
    L::NTuple{N, Float64}         # physical size (without PML)
    dpml::Float64                 # thickness of the PML in space ...
    pml::NTuple{N, Float64}       # ... and along the coordinate of each axis
    Rpml::Float64
    resolution::Float64
    n::NTuple{N, Int}             # interior nodes per axis
    h::NTuple{N, Float64}         # spacing per axis
    edges::NTuple{N, Symbol}      # of each axis: :pml (both ends), :center (from a center out to a PML) or :periodic
    scales::Function              # coordinates ↦ length of a unit step along each axis, those without nodes last
    position::Function            # coordinates ↦ point in the line, the plane or space
    uneven::NTuple{N, Vector{Float64}}    # wall, nodes, wall of an axis with uneven spacing, from the first wall; empty if even
    center::Union{Nothing, NTuple{N, Float64}}    # coordinates of the center, if not the default of `center`
end
_cartesian(g::Grid) = g.position === identity
# Every node stands for a ring around the z axis: the grid of coordinates without their angle
_rings(g::Grid{N}) where {N} = length(g.position(center(g))) > N
# Steps have the length of their coordinate everywhere
_coordinate_steps(g::Grid{N}) where {N} =
    _cartesian(g) || all(q -> all(≈(1), real.(g.scales(q)[1:N])), Iterators.product((range(0, l, 9) for l in g.L)...))
_cylindrical(g::Grid) = _rings(g) && g.edges == (:center, :pml)
_even(g::Grid) = all(isempty, g.uneven)

function Grid(
    L::NTuple{N, Real};
    resolution::Real = 20,
    dpml::Real = 0.5,
    Rpml::Real = 1e-8,
    fine_box = nothing,
    coarsening::Real = 2,
) where {N}
    resolution > 0 || throw(ArgumentError("resolution must be positive"))
    dpml > 0 || throw(ArgumentError("dpml must be positive"))
    0 < Rpml < 1 || throw(ArgumentError("Rpml must lie in (0, 1)"))
    all(>(0), L) || throw(ArgumentError("lengths must be positive"))
    n = ntuple(i -> round(Int, (L[i] + 2dpml) * resolution), N)
    h = ntuple(i -> (L[i] + 2dpml) / (n[i] + 1), N)
    uneven = ntuple(_ -> Float64[], N)
    if fine_box !== nothing
        fine = fine_box isa Number ? ntuple(_ -> fine_box, N) : Tuple(fine_box)
        length(fine) == N || throw(DimensionMismatch("fine_box has $(length(fine)) lengths, the grid has $N axes"))
        all(0 .< fine .<= L) || throw(ArgumentError("fine_box must be positive and fit in the grid"))
        coarsening >= 1 || throw(ArgumentError("coarsening must be ≥ 1"))
        uneven = ntuple(i -> _uneven_axis(n[i], h[i], fine[i], coarsening), N)
    end
    Grid{N}(
        Float64.(L),
        Float64(dpml),
        ntuple(_ -> Float64(dpml), N),
        Float64(Rpml),
        Float64(resolution),
        fine_box === nothing ? n : length.(uneven) .- 2,
        h,
        ntuple(_ -> :pml, N),
        q -> map(one, q),
        identity,
        uneven,
        nothing,
    )
end

# The even grid of any coordinates. `position` and `scales` take the coordinates of the axes; `scales` has the length of a step along each
# of them, then along those without nodes.
# Along a :center axis node i is at (i − ½)h: none at 0, where the equation is singular, and the face there has no length, so it needs
# no boundary condition (M.-C. Lai, "A note on finite difference discretizations for Poisson equation on a disk"). The field is zero past
# the PML.
function _grid(
    position,
    scales,
    L::NTuple{N, Float64},
    edges;
    resolution,
    dpml,
    Rpml,
    rotations = 1,
    center = nothing,
) where {N}
    Grid(L; resolution, dpml, Rpml)            # checks the numbers
    rotations >= 1 || throw(ArgumentError("rotations must be ≥ 1"))
    steps = [round.(real.(scales(q)); sigdigits = 12) for q in Iterators.product((range(0, l, 33) for l in L)...)]
    longest(a) = maximum(s -> s[a], steps)
    # the PML is at least dpml thick everywhere
    pml = ntuple(
        a ->
            edges[a] === :periodic ? 0.0 :
            dpml / minimum(s -> s[a], selectdim(steps, a, edges[a] === :pml ? [1, 33] : [33])),
        N,
    )
    all(isfinite, pml) || throw(ArgumentError("a step along an axis has no length at its PML"))
    wedges = lcm(4, rotations)                 # with 4 there is every mirror and quarter turn
    n = ntuple(N) do a
        edges[a] === :periodic && return wedges * ceil(Int, L[a] * longest(a) * resolution / wedges)
        round(Int, (L[a] + (edges[a] === :pml ? 2 : 1) * pml[a]) * longest(a) * resolution)
    end
    h = ntuple(N) do a
        edges[a] === :periodic ? L[a] / n[a] :
        edges[a] === :pml ? (L[a] + 2pml[a]) / (n[a] + 1) : (L[a] + pml[a]) / (n[a] + 0.5)
    end
    uneven = ntuple(_ -> Float64[], N)
    Grid{N}(L, Float64(dpml), pml, Float64(Rpml), Float64(resolution), n, h, edges, scales, position, uneven, center)
end

# Keeps the nodes of the even axis in the box and one on each side, so that every cell in the box has the width h
function _uneven_axis(n, h, fine, coarsening)
    middle = (n + 1) / 2
    first_kept = max(floor(Int, middle - fine / 2h), 1)
    outside = first_kept * h
    steps = Float64[]                                    # from the box to the wall
    while sum(steps; init = 0.0) < outside
        push!(steps, min(1.2 * (isempty(steps) ? h : last(steps)), coarsening * h))
    end
    steps .*= outside / sum(steps)
    before = [0.0; outside .- cumsum(steps)[(end - 1):-1:1]]
    kept = (first_kept:(n + 1 - first_kept)) .* h
    [before; kept; ((n + 1) * h) .- reverse(before)]
end
# Along a :pml axis: the distance from the first wall to node i (i + ½: halfway to the next), the length of the link after node i,
# and the width of the cell of node i, which reaches halfway to its neighbors
function _from_wall(g::Grid, axis, i)
    x = g.uneven[axis]
    isempty(x) && return i * g.h[axis]
    k = floor(Int, i)
    k == i ? x[k + 1] : (x[k + 1] + x[k + 2]) / 2
end
# A range times h rounds differently from its elements times h: an even axis keeps the positions it always had
_from_wall(g::Grid, axis, i::AbstractRange) =
    isempty(g.uneven[axis]) ? i .* g.h[axis] : [_from_wall(g, axis, k) for k in i]
_link_length(g::Grid, axis, i) = isempty(g.uneven[axis]) ? g.h[axis] : g.uneven[axis][i + 2] - g.uneven[axis][i + 1]
_cell_width(g::Grid, axis, i) = (_link_length(g, axis, i - 1) + _link_length(g, axis, i)) / 2
Grid(L::Real; kw...) = Grid((L,); kw...)

"""
    PolarGrid(R; resolution=20, dpml=0.5, Rpml=1e-8, rotations=1)

Polar grid of the disc `r < R` in 2D, surrounded by a PML. Its axes are `(r, φ)`: points are given as `(r, φ)`, and the
[`center`](@ref) is the origin.

- `resolution`: nodes per unit length along `r`, and along the circle `r = R`. The nodes get closer toward the center.
- `dpml`, `Rpml`: as in [`Grid`](@ref).
- `rotations`: N, for a design with the symmetry `:cN`. It makes the number of angles a multiple of N; it always is one of 4.

Works with [`ScalarHelmholtz`](@ref), [`TEHelmholtz`](@ref) and [`AcousticHelmholtz`](@ref). Solutions hold `√r u` instead of the field `u`,
which keeps the matrices symmetric. The wave speed is not corrected on this grid, so check results at a higher `resolution`.
"""
PolarGrid(R::Real; resolution::Real = 20, dpml::Real = 0.5, Rpml::Real = 1e-8, rotations::Integer = 1) = _grid(
    q -> (q[1] * cos(q[2]), q[1] * sin(q[2])),
    q -> (one(q[1]), q[1]),
    (Float64(R), 2π),
    (:center, :periodic);
    resolution,
    dpml,
    Rpml,
    rotations,
)

"""
    RadialGrid(R; resolution=20, dpml=0.5, Rpml=1e-8)

The [`PolarGrid`](@ref) for structures and fields that depend on `r` alone: a 1D grid of rings, for circularly symmetric designs around
a source at the origin. A source at `r > 0` is a ring. With `correct_wave_speed = false` it gives the results of the polar grid.
"""
RadialGrid(R::Real; resolution::Real = 20, dpml::Real = 0.5, Rpml::Real = 1e-8) =
    _grid(q -> (q[1], zero(q[1])), q -> (one(q[1]), q[1]), (Float64(R),), (:center,); resolution, dpml, Rpml)

"""
    CylindricalGrid(R, H; resolution=20, dpml=0.5, Rpml=1e-8)

Grid of the cylinder `r < R`, `0 < z < H` in 3D, surrounded by a PML, for structures that are circularly symmetric around the z axis. They
depend on `(r, z)` alone, so a 3D problem has the size of a 2D one: every node stands for a ring. Points are given as `(r, z)`.

Works with [`Maxwell3D`](@ref), for dipoles on the axis, and with [`ScalarHelmholtz`](@ref), [`TEHelmholtz`](@ref) and
[`AcousticHelmholtz`](@ref), for circularly symmetric waves. The symmetry of a design can be `:mirror_z`. The keywords are those of
[`Grid`](@ref).
"""
CylindricalGrid(R::Real, H::Real; resolution::Real = 20, dpml::Real = 0.5, Rpml::Real = 1e-8) = _grid(
    q -> (q[1], zero(q[1]), q[2]),
    q -> (one(q[1]), one(q[1]), q[1]),
    (Float64(R), Float64(H)),
    (:center, :pml);
    resolution,
    dpml,
    Rpml,
)

Base.ndims(::Grid{N}) where {N} = N
Base.size(g::Grid) = g.n
Base.length(g::Grid) = prod(g.n)

"""
    coordinates(grid) -> NTuple of coordinate vectors

Node coordinates along each axis, shifted so that the PML/physical interface sits near 0. On a polar grid, `r` and `φ`.
"""
coordinates(g::Grid{N}) where {N} =
    ntuple(i -> g.edges[i] === :pml ? _from_wall(g, i, 1:g.n[i]) .- g.pml[i] : ((1:g.n[i]) .- 0.5) .* g.h[i], N)

# Arrays of size(grid): the points of the nodes in the plane, and the product of the scales, so that a cell has the volume
# `_volume_factor` × prod(h)
_positions(g::Grid) = [g.position(q) for q in Iterators.product(coordinates(g)...)]
function _volume_factor(g::Grid{N}) where {N}
    width(a, i) = isempty(g.uneven[a]) ? 1.0 : _cell_width(g, a, i) / g.h[a]
    volume(q, I) = prod(g.scales(q)) * prod(width(a, I[a]) for a in 1:N)
    [volume(q, I) for (q, I) in zip(Iterators.product(coordinates(g)...), CartesianIndices(size(g)))]
end

# The node next to I along an axis (step ±1), or `nothing` past the last one. Inward from the first node of a :center axis lies the node
# across the center, and a ring is its own far side.
function _neighbor(g::Grid{N}, I::CartesianIndex{N}, axis, step) where {N}
    i = I[axis] + step
    at(a, i) = CartesianIndex(ntuple(d -> d == a ? i : I[d], N))
    g.edges[axis] === :periodic && return at(axis, mod1(i, g.n[axis]))
    g.edges[axis] === :center && i == 0 && return _across(g, I, axis)
    1 <= i <= g.n[axis] ? at(axis, i) : nothing
end
function _across(g::Grid{N}, I, axis) where {N}
    _rings(g) && return I
    x = coordinates(g)
    point(J, side) = g.position(ntuple(a -> a == axis ? side * x[a][J[a]] : x[a][J[a]], Val(N)))
    target = point(I, -1)
    distance, J = findmin(
        J -> hypot((point(J, 1) .- target)...),
        CartesianIndices(ntuple(a -> a == axis ? (1:1) : (1:g.n[a]), N)),
    )
    distance < 1e-6 * hypot(minimum(g.h), target...) ? J : nothing
end

# Links between neighboring nodes along each axis, those to the walls included
_n_links(g::Grid, axis) = g.edges[axis] === :periodic ? g.n[axis] : g.n[axis] + 1
# The last link of each axis, with the links of axis 1 first
_last_links(g::Grid{N}) where {N} = cumsum(_n_links(g, c) * length(g) ÷ g.n[c] for c in 1:N)

# The largest extent of a set of nodes in space
function _extent(g::Grid{N}, nodes) where {N}
    cart = CartesianIndices(size(g))[nodes]
    if _cartesian(g)
        return maximum((maximum(I[a] for I in cart) - minimum(I[a] for I in cart) + 1) * g.h[a] for a in 1:N)
    end
    x = _positions(g)[cart]
    extent(a) = maximum(p[a] for p in x) - minimum(p[a] for p in x)
    widest = maximum(extent(a) for a in eachindex(x[1]))
    (_rings(g) ? max(2maximum(first, x), widest) : widest) +
    g.h[1] * g.scales(getindex.(coordinates(g), Tuple(last(cart))))[1]
end

"""
    pml_distance(grid) -> Array

Distance from each node to the PML: the physical region is `[0, L]` along each axis in
[`coordinates`](@ref), so a node inside the PML has a negative distance. In other coordinates it is measured as in the PML.
"""
function pml_distance(g::Grid{N}) where {N}
    xs = coordinates(g)
    in_space(a, x) = x * g.dpml / g.pml[a]
    distance(a, x) =
        g.edges[a] === :pml ? in_space(a, min(x, g.L[a] - x)) : g.edges[a] === :center ? in_space(a, g.L[a] - x) : Inf
    [minimum(distance(a, xs[a][I[a]]) for a in 1:N) for I in CartesianIndices(size(g))]
end

"""
    center(grid) -> NTuple

Coordinates of the center of the grid: the origin of a polar one. Symmetries are about this point.
"""
center(g::Grid{N}) where {N} =
    g.center !== nothing ? g.center :
    ntuple(i -> g.edges[i] === :pml ? _from_wall(g, i, (g.n[i] + 1) / 2) - g.pml[i] : 0.0, N)

"""
    nearest_index(grid, point) -> CartesianIndex

Index of the node closest to `point` (a number in 1D or a tuple). The point must lie in the box, PML included.
"""
function nearest_index(g::Grid{N}, p) where {N}
    p = _point(g, p)
    _check_in_box(g, p)
    CartesianIndex(ntuple(N) do i
        k = round(Int, _node_number(g, i, p[i]))
        g.edges[i] === :periodic ? mod1(k, g.n[i]) : clamp(k, 1, g.n[i])
    end)
end
# A coordinate counted in nodes, or in links
function _node_number(g::Grid, axis, x; links = false)
    shift = links ? 0.5 : 0.0
    g.edges[axis] === :pml || return x / g.h[axis] + 0.5
    isempty(g.uneven[axis]) && return (x + g.pml[axis]) / g.h[axis] + shift
    points = _from_wall(g, axis, (1:(g.n[axis] + links)) .- shift)
    k = clamp(searchsortedlast(points, x + g.pml[axis]), 1, max(length(points) - 1, 1))
    length(points) == 1 ? 1.0 : k + (x + g.pml[axis] - points[k]) / (points[k + 1] - points[k])
end

# `p` as a tuple with one coordinate per axis
function _point(::Grid{N}, p) where {N}
    p = p isa Number ? (p,) : Tuple(p)
    length(p) == N || throw(DimensionMismatch("got $(length(p)) coordinates, the grid has $N"))
    p
end

function _check_in_box(g::Grid{N}, p) where {N}
    inside(i) = g.edges[i] === :periodic || (g.edges[i] === :pml ? -g.pml[i] : 0) <= p[i] <= g.L[i] + g.pml[i]
    all(inside, 1:N) || throw(ArgumentError("the point $p is outside the simulation box"))
end

# The pairs of different axes: the off-diagonal entries of a symmetric tensor
_axis_pairs(::Val{1}) = ()
_axis_pairs(::Val{2}) = ((1, 2),)
_axis_pairs(::Val{3}) = ((2, 3), (1, 3), (1, 2))
