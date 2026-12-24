# Maxwell's equations around an axis: ε depends on (r, z), and the field on the angle as
#
#   E_r, E_z ∝ cos(mφ),   E_φ ∝ sin(mφ),   H_φ ∝ cos(mφ),   H_r, H_z ∝ sin(mφ) ,
#
# so ∂_φ is a number ±m, and K and M stay complex symmetric. A dipole on the axis excites m = 0 along z and m = 1 across it.
#
# The unknowns are (E_r, E_z, r E_φ), on the links along r, on those along z and on the nodes. With lengths s = (s_r, s_z, r) of a unit
# step, stretched by the PML, and V = Πs, the curl is that of a flat grid, and all geometry is in the weights V/s_c² of ε and s_c²/V of
# curl E: the UPML of `Maxwell3D` with one more length. For m = 0 there is no E_φ.
#
# The first link along r is the axis itself. The cells of the others and of the nodes fill the cylinder, so nothing on the axis enters
# the curl: E_r there is an unknown of its own that no source excites.
"""
    Maxwell3D(grid::CylindricalGrid; ω_pml, azimuthal_order=0, correct_wave_speed=true)

The same equations for circularly symmetric structures, on a [`CylindricalGrid`](@ref). `azimuthal_order` is 0 for a dipole along the axis
and 1 for a dipole across it. The source must be on the axis: `dipole_source(physics, (0, z), axis)`.
"""
function Maxwell3D(g::Grid{2}; ω_pml::Real, azimuthal_order::Integer = 0, correct_wave_speed::Bool = true)
    _cylindrical(g) || throw(ArgumentError("Maxwell3D needs a 3D `Grid` or a `CylindricalGrid`"))
    m = azimuthal_order
    m in (0, 1) || throw(ArgumentError("azimuthal_order must be 0 (dipole along the axis) or 1 (across it)"))
    (nr, nz), h = g.n, g.h[1]
    along(axis, is) = [_stretched(g, axis, i, ω_pml) for i in is]          # (length r, stretch)
    r_node, r_link = along(1, 1:nr), along(1, (0:nr) .+ 0.5)
    r_link[1] = (h / 8, r_link[1][2])                                      # any weight but 0
    z_node, z_link = last.(along(2, 1:nz)), last.(along(2, (0:nz) .+ 0.5))
    weight(f, rs, zs) = ComplexF64[f(r, s, t) for (r, s) in rs, t in zs][:]
    Id(n) = sparse(1.0I, n, n)
    off_axis = Id(nr + 1)
    off_axis[1, 1] = 0
    Dr, Dz = off_axis * _difference(g, 1), _difference(g, 2)
    average = [kron(Id(nz), _link_average(nr)); kron(_link_average(nz), Id(nr))]
    Λ = [weight((r, s, t) -> r * t / s, r_link, z_node); weight((r, s, t) -> r * s / t, r_node, z_link)]
    curl = [kron(Dz, off_axis) -kron(Id(nz + 1), Dr)]                                             # H_φ
    μinv = weight((r, s, t) -> r / (s * t), r_link, z_link)
    if m != 0
        average = [average; Id(nr * nz)]
        append!(Λ, weight((r, s, t) -> s * t / r, r_node, z_node))
        n_φ, n_r, n_z = size(curl, 1), nr * (nz + 1), (nr + 1) * nz
        curl = [
            curl spzeros(n_φ, nr * nz)
            spzeros(n_r, n_z) -m*Id(n_r) -kron(Dz, Id(nr))                                    # H_r
            m*kron(Id(nz), off_axis) spzeros(n_z, n_r) kron(Id(nz), Dr)
        ]                      # H_z
        append!(μinv, weight((r, s, t) -> s / (r * t), r_node, z_link))
        append!(μinv, weight((r, s, t) -> t / (r * s), r_link, z_node))
    end
    c = correct_wave_speed ? _wave_speed_constant(g, ω_pml) : 0.0
    Maxwell3D{2}(g, Float64(ω_pml), dropzeros(curl), μinv, average, Λ, c, Ref{_MaxwellMatrices}(nothing))
end

# On the first ring, half a step from the axis: E_z for a dipole along the axis, E_φ = −E_x for one across it
function dipole_source(prob::Maxwell3D{2}, point, axis::Integer)
    g, n = prob.grid, _last_links(prob.grid)
    (nr, nz), across = g.n, system_size(prob) > n[2]
    r, z = _point(g, point)
    r == 0 || throw(ArgumentError("on a CylindricalGrid the dipole must be on the axis: use the point (0, z)"))
    _check_in_box(g, (r, z))
    axis == (across ? 1 : 3) || throw(
        ArgumentError("azimuthal_order 0 is for a dipole along z (axis 3), azimuthal_order 1 for one along x (axis 1)"),
    )
    b = zeros(ComplexF64, system_size(prob))
    for (k, w) in _shares(_node_number(g, 2, z; links = !across), nz + !across)
        b[(across ? n[2] : n[1]) + (k - 1) * nr + 1] += across ? -2w / g.h[1] : w
    end
    b
end

function _unknowns(physics::Maxwell3D{2})
    g = physics.grid
    (nr, nz), middle = g.n, _from_wall(g, 2, (g.n[2] + 1) / 2)
    points(rs, zs) = [(r * g.h[1], 0.0, z * g.h[2] - middle) for r in rs, z in zs][:]
    x = [points(0:nr, 1:nz), points((1:nr) .- 0.5, (0:nz) .+ 0.5), points((1:nr) .- 0.5, 1:nz)]
    n = system_size(physics)
    reduce(vcat, x)[1:n], reduce(vcat, fill.((1, 3, 2), length.(x)))[1:n]
end
