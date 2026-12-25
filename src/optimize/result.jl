# What an optimization returns.

"""
    CavityResult

What the optimizers return.

- `value`: LDOS at the resonance frequency, relative to vacuum.
- `Q`: quality factor.
- `ε`: permittivity on the nodes, an array of `size(grid)`. A field that crosses surfaces needs more than this: to solve again, pass
  `Uriel.Solve.material(problem.physics, problem.design, p)`.
- `p`: design variables; pass them as `p0` to continue a run.
- `resonance`: the mode, with its complex frequency `resonance.ω` and field `resonance.u`.
- `constraint`: relative detuning `(Re ω₀ − ω)/ω`.
- `history`: `value`, `ω₀` and `constraint` for each evaluation.
- `evaluations`: pole solves used.
- `return_code`: `:MAXEVAL_REACHED` when the budget is spent, `:SUCCESS` at a zero gradient, `:STALLED` when no
  further step improves the design, `:LEFT` when `leave` ended the run.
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
# `pole`: its ω̂₀ if known; only the starting point of the eigensolve
function _report(c, p, history, code, used, pole = nothing)
    ε = material(c.physics, c.design, p)
    (pole === nothing || !isfinite(pole)) &&
        ((pole,) = source_pole(c.condensed, ε, c.ω, c.source[c.condensed.keep]; c.near_field))
    # the fit of a poor design can lie far off, and the search from there ends at the static fields, ω = 0
    abs(pole - c.ω) < c.ω / 2 || (pole = c.ω)
    r = resonance(c.physics, ε, pole; x0 = c.source)
    L = ldos(c.physics, ε, real(r.ω), c.source) / c.ldos_scale
    r = Resonance(r.ω, expand_field(c.physics, r.u), r.converged)   # on the full grid
    CavityResult(
        collect(Float64, p),
        reshape(permittivity(c.design, p), size(c.design.grid)),
        L,
        r,
        quality_factor(r),
        (real(r.ω) - c.ω) / c.ω,
        (; history..., constraint = (real.(history.ω₀) .- c.ω) ./ c.ω),
        code,
        used,
    )
end
