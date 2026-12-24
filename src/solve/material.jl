# What a physics needs to know of a design. One value of ε per grid node if its field is along every
# surface, else the tensor of `surface_average`: on the links between nodes and, off its diagonal, on the nodes.
# (`Elasticity2D`: `surface_average_elastic`, on the cells.)

"""
    material(physics, design, p) -> Vector{ComplexF64}

The material of the design variables `p` in the form `physics` solves with: pass it to [`ldos`](@ref) or
[`resonance`](@ref) as `ε`.
"""
material(::AbstractResonanceProblem, d::DesignRegion, p) = permittivity(d, p)
material_vjp(::AbstractResonanceProblem, d::DesignRegion, p, g) = design_vjp(d, p, g)
_vacuum(p::AbstractResonanceProblem) = ones(ComplexF64, parameter_length(p))
# the entries of `material` that change with the design
_design_entries(::AbstractResonanceProblem, d::DesignRegion) = d.indices

for f in (:material, :material_vjp, :_design_entries)
    @eval $f(p::SymmetryReduced, d::DesignRegion, a...) = $f(p.full, d, a...)
end
_vacuum(p::SymmetryReduced) = _vacuum(p.full)

const _PERMITTIVITY = (identity, one)

# [ε − T_cc on the edges; T_yz; T_xz; T_xy], ε with the wave speed compensated
function material(p::Maxwell3D, d::DesignRegion, x)
    n = system_size(p)
    a = surface_average(d, x, p.average, _PERMITTIVITY)
    [_compensated.(a[1:n], p.wave_speed_constant) .- a[(n + 1):(2n)]; a[(2n + 1):end]]
end
function material_vjp(p::Maxwell3D, d::DesignRegion, x, g)
    ge = g[1:system_size(p)]
    a = surface_average(d, x, p.average, _PERMITTIVITY)
    slope = _compensated_slope.(a[eachindex(ge)], p.wave_speed_constant)
    surface_average_vjp(d, x, p.average, _PERMITTIVITY, [slope .* ge; -ge; g[(length(ge) + 1):end]])
end
_vacuum(p::Maxwell3D) =
    [fill(ComplexF64(_compensated(1, p.wave_speed_constant)), system_size(p)); zeros(_n_tensor_entries(p))]
_design_entries(p::Maxwell3D, d::DesignRegion) = _coefficient_entries(p, d)

# [a + c m − T_cc on the links; T_ab on the nodes; m on the nodes]
function material(p::ScalarWave, d::DesignRegion, x)
    n = size(p.average, 1)
    a, m = surface_average(d, x, p.average, p.coefficient), ComplexF64.(p.mass_function[1].(permittivity(d, x)))
    [a[1:n] .+ p.wave_speed_constant .* (p.average * m) .- a[(n + 1):(2n)]; a[(2n + 1):end]; m]
end
function material_vjp(p::ScalarWave, d::DesignRegion, x, g)
    n, last = size(p.average, 1), _n_coefficients(p)
    ga, gm = g[1:n], g[(last + 1):end]
    gε = p.mass_function[2].(permittivity(d, x)) .* (gm .+ p.wave_speed_constant .* (transpose(p.average) * ga))
    surface_average_vjp(d, x, p.average, p.coefficient, [ga; -ga; g[(n + 1):last]]) .+ design_vjp(d, x, gε)
end
_design_entries(p::ScalarWave, d::DesignRegion) = [_coefficient_entries(p, d); _n_coefficients(p) .+ d.indices]

# the links that touch the design, then its nodes for every pair of axes
function _coefficient_entries(p, d::DesignRegion{N}) where {N}
    n = size(p.average, 1)
    links = findall(>(0), vec(sum(p.average[:, d.indices]; dims = 2)))
    [links; vec([n + (k - 1) * length(p.grid) + i for i in d.indices, k in 1:length(_axis_pairs(Val(N)))])]
end

# [Eₕ and the quartics on the cells; ρ on the nodes]
material(p::Elasticity2D, d::DesignRegion, x) =
    [surface_average_elastic(d, x, p.average, p.modulus); ComplexF64.(p.density[1].(permittivity(d, x)))]
function material_vjp(p::Elasticity2D, d::DesignRegion, x, g)
    last = _n_coefficients(p)
    gε = p.density[2].(permittivity(d, x)) .* g[(last + 1):end]
    surface_average_elastic_vjp(d, x, p.average, p.modulus, g[1:last]) .+ design_vjp(d, x, gε)
end
# the cells that touch the design, for each of their coefficients, then its nodes
function _design_entries(p::Elasticity2D, d::DesignRegion)
    n, last = size(p.average, 1), _n_coefficients(p)
    cells = findall(>(0), vec(sum(p.average[:, d.indices]; dims = 2)))
    [vec(cells .+ (0:n:(last - 1))'); last .+ d.indices]
end
