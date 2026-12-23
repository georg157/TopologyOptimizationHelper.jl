# What an optimization returns.

"""
    CavityResult

Fields: `p` (design variables), `ε` (permittivity, `size(grid)`), `value` (LDOS
enhancement at Re ω₀), `resonance` (the [`Resonance`](@ref) nearest the pole), `Q`, `constraint`
((Re ω₀ − ω)/ω), `history` (per-evaluation `value`, `ω₀`, `constraint`), `return_code`,
`evaluations`.
"""
struct CavityResult{N}
    p::Vector{Float64}
    ε::Array{ComplexF64, N}
    value::Float64
    resonance::Resonance
    Q::Float64
    constraint::Float64
    history::NamedTuple{(:value, :ω₀, :constraint), Tuple{Vector{Float64}, Vector{ComplexF64}, Vector{Float64}}}
    return_code::Symbol
    evaluations::Int
end

function Base.show(io::IO, r::CavityResult)
    print(
        io,
        "CavityResult(value=",
        round(r.value; sigdigits = 6),
        ", ω₀=",
        round(r.resonance.ω; sigdigits = 8),
        ", Q=",
        round(r.Q; sigdigits = 6),
        ", ",
        r.evaluations,
        " evals, ",
        r.return_code,
        ")",
    )
end

# The design with its exact resonance on the whole grid: the eigenvalue nearest the pole
function _report(c, p, history, code, used)
    ε = permittivity(c.design, p)
    pole, = source_pole(c.condensed, ε, c.ω, c.source[c.condensed.keep])
    r = resonance(c.physics, ε, pole; x0 = c.source)
    L = ldos(c.physics, ε, real(r.ω), c.source) / c.ldos_scale
    r = Resonance(r.ω, expand_field(c.physics, r.u), r.converged)   # on the full grid
    CavityResult(
        collect(Float64, p),
        reshape(ε, size(c.design.grid)),
        L,
        r,
        quality_factor(r),
        (real(r.ω) - c.ω) / c.ω,
        (; history..., constraint = (real.(history.ω₀) .- c.ω) ./ c.ω),
        code,
        used,
    )
end
