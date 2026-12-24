# What a physics needs to know of a design. One value of ε per grid node, except for `Maxwell3D`, whose field
# can cross a surface: it takes ε on the edges and a tensor on the nodes (`edge_material`).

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

# [ε_edges; T_yz; T_xz; T_xy], see `edge_material`. Uncorrected: the mean on each edge, and T = 0
function material(p::Maxwell3D, d::DesignRegion, x)
    p.dispersion == 0 && return _mass_coefficients(p, permittivity(d, x))
    n, m = system_size(p), edge_material(d, x, p.average)
    [_corrected.(m[1:n], p.dispersion) .- m[(n + 1):(2n)]; m[(2n + 1):end]]
end
function material_vjp(p::Maxwell3D, d::DesignRegion, x, g)
    ge = g[1:system_size(p)]
    p.dispersion == 0 && return design_vjp(d, x, transpose(p.average) * ge)
    slope = _corrected_slope.(edge_material(d, x, p.average)[eachindex(ge)], p.dispersion)
    edge_material_vjp(d, x, p.average, [slope .* ge; -ge; g[(length(ge) + 1):end]])
end
_vacuum(p::Maxwell3D) = [fill(ComplexF64(_corrected(1, p.dispersion)), system_size(p)); zeros(3length(p.grid))]
function _design_entries(p::Maxwell3D, d::DesignRegion)
    n, N = system_size(p), length(p.grid)
    [
        findall(>(0), vec(sum(p.average[:, d.indices]; dims = 2)))
        vec([n + (k - 1) * N + i for i in d.indices, k in 1:3])
    ]
end
