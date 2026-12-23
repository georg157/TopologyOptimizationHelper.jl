# The textbook 1D cavity: a structure whose resonance is known, to compare optimized designs with.
# Used by cavity_1d.jl and the tests.

"""
    fabry_perot_permittivity(L, x; λ=1, n=round(Int, 2L/λ - 2), ε_high=12, ε_low=1)

Quarter-wave-stack Fabry–Pérot cavity of total length `L` (positions `x ∈ [0, L]`) with a
λ/4 low-index defect at the center, used in the paper as the near-optimal 1D baseline.
Low-index layers are λ/4 thick and high-index layers λ/(4√ε_high) thick; `n` is the
number of high-index layers on each side. Points outside `[0, L]` are `ε_low`.
"""
function fabry_perot_permittivity(
    L::Real,
    x::Real;
    λ::Real = 1,
    n::Integer = round(Int, 2L / λ - 2),
    ε_high::Real = 12,
    ε_low::Real = 1,
)
    (x > L || x < 0 || abs(x - L / 2) < λ / 4) && return float(ε_low)
    d_low = λ / 4
    d_high = d_low / sqrt(ε_high)
    period = d_low + d_high
    for k in 0:n
        s = λ / 4 + k * period
        s < abs(x - L / 2) <= s + d_high && return float(ε_high)
    end
    float(ε_low)
end
