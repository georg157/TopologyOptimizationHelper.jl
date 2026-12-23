"""
    SubpixelProjection(β, η=0.5; radius_factor=0.55)

Projection with sub-pixel smoothing of the material interface (after Hammond et al.):
pixels whose filtered density crosses η within `radius_factor × h` of their center get a
fill-factor-weighted average of the projected values on either side. This keeps the
gradient nonzero even for β = ∞, so binary designs can still be refined.
"""
struct SubpixelProjection <: AbstractProjection
    β::Float64
    η::Float64
    radius_factor::Float64
end
SubpixelProjection(β; η = 0.5, radius_factor = 0.55) = SubpixelProjection(β, η, radius_factor)

# Within reach of the interface the pixel mixes the projections of the filtered density at its
# two ends, x̃ ± |∇ρ̃|R, the end across the interface measured from η, by fill factor F
function _project(P::SubpixelProjection, x̃, h2, R)
    β, η = P.β, P.η
    s = sqrt(h2)
    d = (η - x̃) / s                 # signed distance to the interface
    (h2 > 0 && abs(d) <= R) || return threshold(x̃, β, η), _threshold′(x̃, β, η), 0.0
    r = d / R
    F, dF = 0.5 - 15 / 16 * r + 5 / 8 * r^3 - 3 / 16 * r^5, -15 / 16 * (1 - r^2)^2 / R
    lo, hi = max(x̃, η) - s * R, min(x̃, η) + s * R
    jump = threshold(hi, β, η) - threshold(lo, β, η)
    tlo, thi = (1 - F) * _threshold′(lo, β, η), F * _threshold′(hi, β, η)
    ρ = threshold(lo, β, η) + F * jump
    ρ, -dF / s * jump + (x̃ < η ? thi : tlo), (-dF * d / s * jump + R * (thi - tlo)) / 2s
end

uses_spatial_gradient(::SubpixelProjection) = true
