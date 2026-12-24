# Coordinates of the user's choice: a map from them to points in space, from which the rest follows.
#
# - Lengths of a step along each axis: s_a = |∂x/∂q_a|. The axes must cross at right angles; the equations then need nothing else.
# - The other side of an axis that starts at a center (r → −r): the node at the image of the negative coordinate.
# - The PML makes a coordinate complex, so the map must be a formula that takes complex numbers, and s_a² is Σ(∂x)² without absolute values.

# ∂x/∂q_a at q for every axis a. Cauchy's integral over a circle around q_a is exact to round-off for a smooth formula.
const _CIRCLE = ntuple(k -> 0.05 * cispi(k / 8), 16)
function _tangents(map, q::NTuple{N, Number}) where {N}
    ntuple(Val(N)) do a
        around =
            Base.map(δ -> ComplexF64.(map(ntuple(b -> b == a ? q[b] + δ : complex(q[b]), Val(N))...)) ./ δ, _CIRCLE)
        reduce((x, y) -> x .+ y, around) ./ length(_CIRCLE)
    end
end
# The square root is positive at real coordinates, and followed from there to complex ones, where its sign is not obvious.
_step_lengths(map) = function (q)
    squares(t) = Base.map(v -> sum(x -> x^2, v), _tangents(map, real.(q) .+ t .* im .* imag.(q)))
    lengths = Base.map(x -> sqrt(max(real(x), 0)), squares(0))
    eltype(q) <: Real && return lengths
    lengths = complex.(lengths)
    all(iszero, imag.(q)) && return lengths
    for t in 0.25:0.25:1
        lengths = Base.map((s, x) -> real(sqrt(x) * conj(s)) < 0 ? -sqrt(x) : sqrt(x), lengths, squares(t))
    end
    lengths
end

"""
    Grid(map, (L₁, L₂, …); edges, center, resolution=20, dpml=0.5, Rpml=1e-8, rotations=1)

Grid in coordinates of your choice. `map` takes the coordinates and returns the point in space, as a tuple. The axes must cross at right
angles, and `map` must be a formula that also takes complex numbers, since the PML uses them: `sinh` grades a spacing well, while a `sin`
with a short period grows fast there and is refused. Points, as in [`point_source`](@ref), are given in these coordinates; masks, sizes and
symmetries are in space.

- `L₁`, `L₂`, …: length of each coordinate, which runs from 0 to `L`.
- `edges`: what bounds each axis, a tuple of
  - `:pml`: a PML before 0 and after `L` (the default),
  - `:center`: a PML after `L` only. At 0 is a center, and `-q` is the point across it, like a radius,
  - `:periodic`: `L` is the same point as 0, like an angle.
- `center`: coordinates of the center, where masks go by default and about which symmetries turn. Default: 0 along a `:center` or `:periodic`
  axis, the middle along others.
- `rotations`: N, which makes the number of nodes on a `:periodic` axis a multiple of N, for a design with the symmetry `:cN`.
- `resolution`: nodes per unit length in space, where the steps along an axis are longest.
- `dpml`: thickness of the PML in space.

Works with [`ScalarHelmholtz`](@ref), [`TEHelmholtz`](@ref) and [`AcousticHelmholtz`](@ref), and with [`Maxwell3D`](@ref) if every edge is
`:pml`. The wave speed is corrected only where every step has the length of its coordinate.

```julia
# elliptic coordinates with foci at x = ±0.5
ellipse = Grid((u, v) -> (0.5cosh(u) * cos(v), 0.5sinh(u) * sin(v)), (2.0, 2π); edges = (:center, :periodic), center = (0, π / 2))
```
"""
function Grid(
    map::Function,
    L::NTuple{N, Real};
    edges = ntuple(_ -> :pml, N),
    center = nothing,
    resolution::Real = 20,
    dpml::Real = 0.5,
    Rpml::Real = 1e-8,
    rotations::Integer = 1,
) where {N}
    length(edges) == N || throw(DimensionMismatch("got $(length(edges)) edges for $N axes"))
    all(in((:pml, :center, :periodic)), edges) || throw(ArgumentError("edges must be :pml, :center or :periodic"))
    length(map((L ./ 2)...)) == N || throw(ArgumentError("the map must return a point with $N coordinates"))
    _check_coordinates(map, L)
    position(q) = map(q...)
    g = _grid(position, _step_lengths(map), Float64.(L), Tuple(edges); resolution, dpml, Rpml, rotations, center)
    _check_center(g)
    g
end

# Points spread over the box, off its edges
_samples(L) = Iterators.product((l .* (0.03:0.188:1) for l in L)...)

function _check_coordinates(map, L)
    for q in _samples(L)
        t = _tangents(map, q)
        moved(a, δ) = map((q .+ δ .* (eachindex(q) .== a))...)
        real_step = [(moved(a, 1e-5) .- moved(a, -1e-5)) ./ 2e-5 for a in eachindex(q)]
        size = maximum(sqrt(sum(abs2, v)) for v in t)
        all(maximum(abs, t[a] .- real_step[a]) < 1e-5 * size for a in eachindex(q)) ||
            throw(ArgumentError("the map must be a smooth formula that also takes complex coordinates"))
        all(abs(sum(t[a] .* t[b])) < 1e-8 * size^2 for a in eachindex(q) for b in 1:(a - 1)) ||
            throw(ArgumentError("the axes of the map must cross at right angles"))
    end
end
function _check_center(g::Grid)
    axis = findfirst(==(:center), g.edges)
    axis === nothing && return
    all(I -> _neighbor(g, I, axis, -1) !== nothing, first(eachslice(CartesianIndices(size(g)); dims = axis))) || throw(
        ArgumentError("a :center axis needs a map that sends -q to another node: for polar coordinates, all angles"),
    )
end
