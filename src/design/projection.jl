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

"""
    TanhProjection(β, η=0.5)

Smoothed Heaviside threshold `ρ̂ = [tanh(βη) + tanh(β(ρ̃−η))] / [tanh(βη) + tanh(β(1−η))]`.
`β = Inf` gives a hard step (zero gradient almost everywhere; use [`SubpixelProjection`](@ref)
instead if you need β = ∞).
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
