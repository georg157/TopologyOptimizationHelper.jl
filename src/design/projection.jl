# Projections: from the filtered density to a (nearly) binary one, pixel by pixel.

# A projection defines `_project(P, x̃, h2, R) -> (ρ̂, ∂ρ̂/∂x̃, ∂ρ̂/∂h2)` for one pixel of radius
# `R`, with `h2 = |∇ρ̃|²` (0 unless `uses_spatial_gradient(P)`).
abstract type AbstractProjection end

"""
    NoProjection()

Identity projection: ρ̂ = ρ̃.
"""
struct NoProjection <: AbstractProjection end
_project(::NoProjection, x̃, h2, R) = x̃, 1.0, 0.0

# β = Inf gives a hard step, with zero gradient almost everywhere; `SubpixelProjection` is the one to use at β = ∞.
"""
    TanhProjection(β, η=0.5)

Smoothed step that pushes the filtered density `ρ̃` toward 0 or 1:
`[tanh(βη) + tanh(β(ρ̃ − η))] / [tanh(βη) + tanh(β(1 − η))]`.

- `β`: steepness; 8 suits most designs. [`optimize_binary`](@ref) raises it by itself.
- `η`: threshold.
"""
struct TanhProjection <: AbstractProjection
    β::Float64
    η::Float64
end
TanhProjection(β; η = 0.5) = TanhProjection(β, η)
_project(P::TanhProjection, x̃, h2, R) = threshold(x̃, P.β, P.η), _threshold′(x̃, P.β, P.η), 0.0

"""
    threshold(x, β, η)

Scalar smoothed Heaviside used by the projections.
"""
function threshold(x, β, η)
    isinf(β) && return x > η ? one(x) : zero(x)
    (tanh(β * η) + tanh(β * (x - η))) / (tanh(β * η) + tanh(β * (1 - η)))
end
_threshold′(x, β, η) = isinf(β) ? 0.0 : β * sech(β * (x - η))^2 / (tanh(β * η) + tanh(β * (1 - η)))

uses_spatial_gradient(::AbstractProjection) = false

# The mean of a coefficient a(ρ) in a pixel and its excess over the harmonic mean, see `SubpixelProjection`. Other projections
# do not see the surface: a at the pixel's own density, and no excess
function _mean_and_excess(P::AbstractProjection, x̃, h2, R, a, a′)
    ρ, dρ, _ = _project(P, x̃, h2, R)
    z = zero(a(ρ))
    (a(ρ), a′(ρ) * dρ, z), (z, z, z)
end
