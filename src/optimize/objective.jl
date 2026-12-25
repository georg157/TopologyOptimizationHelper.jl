# The pole-matched objective: log LDOS with its gradient, one factorization per design.

"""
    PrecisionLimitError(value, Q)

Thrown by [`PoleObjective`](@ref) when the LDOS is not finite and positive. For a lossless
cavity this happens once Q is so large (≳ 1e13–1e14 at moderate resolution) that the pole's
imaginary part drops below round-off, so Q and the LDOS are noise. To go further,
regularize physically: give the material some loss (complex `ε_max`), which caps
Q ≲ Re ε / Im ε.
"""
struct PrecisionLimitError <: Exception
    value::Float64
    Q::Float64
end
Base.showerror(io::IO, e::PrecisionLimitError) = print(
    io,
    "PrecisionLimitError: objective value $(e.value) at Q ≈ $(e.Q) is not resolvable in double precision ",
    "(Im ω₀ is at round-off level); add material loss (complex ε_max) to cap Q",
)

# What `source_pole` returns: the pole, its gradient, the three fields and A times each
const _Pole = Tuple{ComplexF64, Vector{ComplexF64}, Matrix{ComplexF64}, Matrix{ComplexF64}}

"""
    PoleObjective(problem; pinned=false, factorization=nothing)

Callable objective `o(p, g) -> f` for [`lbfgs_box`](@ref): `f = log L`, with the gradient
written into `g`. One factorization of the condensed system (`condense`) per call, at ω:
its three fields give the pole, and in their span also lies the field at the window frequency,
unless the window is wide (then a second factorization finds it). No eigensolve.

The LDOS at `ω + iW`, `W = min(|ω̂₀ − ω|, Γ_t)`, with ω̂₀ the [`source_pole`](@ref): the LDOS
averaged over a Lorentzian as wide as the pole's distance from the target, without the source's own `near_field`, but never wider than
`Γ_t = 1/(n D)`, the half-width of a mode that lives one light transit of the design region
(`n = √Re ε_max`, `D` its largest extent). Broader "poles" are not cavity modes: with no
dominant mode (a random start) the one-pole estimate is arbitrary, even unphysical, and the
window then stays at `Γ_t`. On target
(`δ = Re ω̂₀ − ω = 0`) it is the LDOS averaged over the mode's own half-width, and detuning
lowers it smoothly. `W` depends on `δ² + Γ²` only, so the objective is smooth even where the
estimate crosses the real axis. With `pinned=true` the gradient is projected tangent to the
ridge δ = 0 (see [`retract`](@ref)).

After each call `o.pole` holds ω̂₀, and `o.history` the per-call `L` and ω̂₀. `factorization` is one of another objective
of the same problem that is no longer needed: its symbolic analysis is reused, at any projection.
"""
mutable struct PoleObjective
    problem::CavityProblem{<:Any, <:Any, <:Condensed}      # abstract: the optimizer compiles once for all problems
    factorization::Any
    pole::ComplexF64
    pinned::Bool          # on the ridge δ = 0: gradient projected along it (see `retract`)
    factorizations::Int
    history::NamedTuple{(:value, :ω₀), Tuple{Vector{Float64}, Vector{ComplexF64}}}
    last::Union{Nothing, Tuple{Vector{Float64}, _Pole}}      # (p, pole) of the last pole solve; reused at the same p only
    window::Any           # the last factorization at a window frequency, on the ridge
    near::Union{Nothing, Nearby}      # what `_estimate_pole` needs of the last factorized design
    Γt::Float64           # widest window: the transit half-width of the design region (`_transit_width`)
end
PoleObjective(c::CavityProblem; pinned = false, factorization = nothing) = PoleObjective(
    condense(c),
    factorization,
    complex(NaN, NaN),
    pinned,
    0,
    (value = Float64[], ω₀ = ComplexF64[]),
    nothing,
    nothing,
    nothing,
    _transit_width(c.design),
)

# The source pole at p, reusing the last one if it was solved at the same p
function _pole!(o::PoleObjective, p, ε)
    c = o.problem
    last = o.last
    last !== nothing && last[1] == p && return last[2]
    o.last = o.near = nothing
    q = c.condensed
    o.factorization = _factor(q, system_matrix(q, ε, c.ω), o.factorization)
    o.factorizations += 1
    pole = source_pole(q, ε, c.ω, c.source[q.keep]; F = o.factorization, near_field = c.near_field)
    o.last = (collect(Float64, p), pole)
    o.pinned && (o.near = _nearby(q, ε, o.factorization, pole))
    pole
end

function (o::PoleObjective)(p::AbstractVector, g::AbstractVector)
    c = o.problem
    prob, design, ω = c.condensed, c.design, c.ω
    ε = material(c.physics, design, p)
    ω̂, gω̂, V = _pole!(o, p, ε)::_Pole
    e = ω̂ - ω
    W = min(abs(e), o.Γt)    # never wider than the broadest mode the region can hold
    ωc = ω + im * W
    A, b = system_matrix(prob, ε, ωc), c.source[prob.keep]
    F = o.factorization
    v = isreal(b) ? _solve_in_span(A, b, V, F)::Union{Nothing, Vector{ComplexF64}} : nothing
    if v === nothing
        if o.near === nothing
            F = o.factorization = _factor(prob, A, F)
        else                        # the next retraction needs the one at ω
            F = o.window = _factor(prob, A, o.window)
        end
        v = (F \ b)::Vector{ComplexF64}
    end
    L, gε, _, dW = ldos_gradient(
        prob,
        ε,
        ωc,
        b;
        F,
        v,
        near_field = c.near_field,
    )::Tuple{Float64, Vector{ComplexF64}, Float64, Float64}
    abs(e) < o.Γt && (gε = gε .+ dW .* ((conj(e) / W) .* gω̂))   # δW = Re(conj(e)/W ⋅ δω̂₀)
    L /= c.ldos_scale
    (isfinite(L) && L > 0) || throw(PrecisionLimitError(L, NaN))
    g .= material_vjp(c.physics, design, p, gε ./ (c.ldos_scale * L))::Vector{Float64}
    o.pinned && _tangent!(g, material_vjp(c.physics, design, p, gω̂)::Vector{Float64}, p)      # tangent to δ = 0
    o.pole = ω̂
    push!(o.history.value, L)
    push!(o.history.ω₀, ω̂)
    log(L)
end

# Whether the source's pole ω̂₀ is a resonance of the structure: 0 < −Im ω̂₀ < Γ_t.
_resonant(o::PoleObjective) = isfinite(o.pole) && 0 < -imag(o.pole) < o.Γt

# Tangent gradient on the ridge with bounds: g − μd, where the scalar μ makes the box-clipped
# direction tangent, Σ dᵢ clip(gᵢ − μdᵢ) = 0 (clip: ≥ 0 at a lower bound, ≤ 0 at an upper
# one). That sum is monotone in μ, so bisection finds it; μ is then exact on the unclipped
# set. The optimizer holds exactly the pixels whose entry points outward of their bound, so a
# step along the rest leaves δ unchanged to first order. Without pixels at bounds this is the
# orthogonal projection g − (g⋅d / d⋅d) d.
function _tangent!(g, d, p)
    # no pixel moves the pole (β = ∞ with no interface in any pixel), or by so little that d² underflows: nothing to project out
    all(x -> abs(x) <= sqrt(floatmin()), d) && return g
    lo, up = p .<= 0, p .>= 1
    clip(μ) = (x = g .- μ .* d; @. ifelse(lo, max(x, 0), ifelse(up, min(x, 0), x)))
    φ(μ) = dot(d, clip(μ))
    μ = dot(g, d) / dot(d, d)
    a, b, h = μ, μ, abs(μ) + 1
    while φ(a) < 0
        a -= h
        h *= 2
    end
    while φ(b) > 0
        b += h
        h *= 2
    end
    for _ in 1:200
        m = (a + b) / 2
        (m == a || m == b) && break
        φ(m) > 0 ? (a = m) : (b = m)
    end
    μ = (a + b) / 2
    free = .!(lo .| up) .| (lo .& (g .- μ .* d .> 0)) .| (up .& (g .- μ .* d .< 0))
    dd = sum(abs2, d[free])
    dd > 0 && (μ = dot(g[free], d[free]) / dd)
    g .-= μ .* d
end
