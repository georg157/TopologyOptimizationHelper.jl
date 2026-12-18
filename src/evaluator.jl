# Cavity problems and the pole-matched LDOS objective with its gradient.

"""
    CavityProblem(physics, design, source, ω; normalize=true, symmetry_reduction=true)

Everything needed to evaluate a cavity design:
`physics` (an [`AbstractResonanceProblem`](@ref)), a [`DesignRegion`](@ref), the source
vector `b`, and the target frequency `ω`. With `normalize=true` LDOS values are reported
as enhancements over the vacuum LDOS of the same source.

`source` is given on the full grid. For a [`SymmetryReduced`](@ref) `physics` it is stored
reduced (`Pᵀb`), and it must be symmetric. A [`Maxwell3D`](@ref) problem is reduced
automatically (`symmetry_reduction=true`) when the design region's mirrors leave the
background invariant and the source has a parity under each of them (see
[`edge_symmetry_map`](@ref)); for the scalar physics, use the grid constructor below.
"""
struct CavityProblem{P <: AbstractResonanceProblem, D <: DesignRegion}
    physics::P
    design::D
    source::Vector{ComplexF64}
    ω::Float64
    ldos_scale::Float64
end
function CavityProblem(
    physics::AbstractResonanceProblem,
    design::DesignRegion,
    b,
    ω::Real;
    normalize::Bool = true,
    symmetry_reduction::Bool = true,
)
    b = ComplexF64.(vec(b))
    symmetry_reduction && (physics = _symmetry_reduced(physics, design, b))
    nb = physics isa SymmetryReduced ? system_size(physics.full) : system_size(physics)
    length(b) == nb || throw(DimensionMismatch("source length $(length(b)) ≠ $nb unknowns"))
    if physics isa SymmetryReduced
        _reduce_symmetric(physics, b) === nothing &&
            throw(ArgumentError("the source is not invariant under the symmetry of the reduced problem"))
        b = ComplexF64.(transpose(physics.P) * b)
    end
    scale = normalize ? vacuum_ldos(physics, ω, b) : 1.0
    CavityProblem(physics, design, b, Float64(ω), scale)
end

# The physics restricted to the symmetric fields when the design's symmetries leave the
# background and the source invariant (vector fields: with the parity the source has).
_symmetry_reduced(physics::AbstractResonanceProblem, design, b) = physics
function _symmetry_reduced(physics::Maxwell3D, design, b)
    sym = design.symmetry
    isempty(sym) && return physics
    g = physics.grid
    invariant(P, x) = norm(P * ((transpose(P) * x) ./ vec(sum(abs2, P; dims = 1))) - x) <= 1e-12 * norm(x)
    Pn = symmetry_map(g, trues(size(g)), sym)
    εb = ComplexF64.(vec(design.ε_background))
    invariant(Pn, εb) || return physics
    parities =
        map(m -> something(findfirst(χ -> invariant(edge_symmetry_map(physics, (m,), (χ,)), b), (1, -1)), 0), sym)
    parities = map(k -> k == 0 ? 0 : (1, -1)[k], parities)
    if any(iszero, parities)
        @info "Solving on the full grid: the source has no parity under $(sym)."
        return physics
    end
    SymmetryReduced(physics, edge_symmetry_map(physics, sym, parities))
end

"""
    CavityProblem(grid, design, source, ω; symmetry_reduction=true, kwargs...)

Convenience constructor using [`ScalarHelmholtz`](@ref) with the PML evaluated at `ω`.
If the design region has symmetries and the background permittivity and the source are
invariant under them, the problem is solved on the symmetric fields only
([`SymmetryReduced`](@ref)). That is exact for the LDOS of the source and its resonances, and
it makes every solve several times cheaper. Set `symmetry_reduction=false` to solve on the
full grid (same results up to round-off).
"""
function CavityProblem(g::Grid, design::DesignRegion, b, ω::Real; symmetry_reduction::Bool = true, kw...)
    prob = ScalarHelmholtz(g; ω_pml = ω)
    if symmetry_reduction && !isempty(design.symmetry)
        P = symmetry_map(g, trues(size(g)), design.symmetry)
        red = SymmetryReduced(prob, P)
        symmetric_source = _reduce_symmetric(red, ComplexF64.(vec(b))) !== nothing
        if symmetric_source && _reduce_symmetric(red, design.ε_background) !== nothing
            return CavityProblem(red, design, b, ω; kw...)
        end
        symmetric_source || @info "Solving on the full grid: the source is not symmetric under $(design.symmetry)."
    end
    CavityProblem(prob, design, b, ω; kw...)
end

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

# --------------------------------------------------------------------------------------
# Pole-matched objective (no eigensolve)

"""
    PoleObjective(problem; pinned=false)

Callable objective `o(p, g) -> f` for [`lbfgs_box`](@ref): `f = log L`, with the gradient
written into `g`. One factorization of `A(ω)` per call, no eigensolve.

The LDOS at `ω + iW`, `W = |ω̂₀ − ω|`, with ω̂₀ the [`source_pole`](@ref): the LDOS
averaged over a Lorentzian as wide as the pole's distance from the target. On target
(`δ = Re ω̂₀ − ω = 0`) it is the LDOS averaged over the mode's own linewidth, and detuning
lowers it smoothly. `W` depends on `δ² + Γ²` only, so the objective is smooth even where the
estimate crosses the real axis. With `pinned=true` the gradient is projected tangent to the
ridge δ = 0 (see [`retract`](@ref)).

After each call `o.stiff` holds `(∇δ, a)`: the gradient of the detuning in `p` and the
single-pole curvature `−∂²f/∂δ² ≈ a = Γ²/(δ² + Γ²)²` along it (`nothing` when pinned).
`o.pole` holds ω̂₀, and `o.history` the per-call `L` and ω̂₀.
"""
mutable struct PoleObjective{C <: CavityProblem}
    problem::C
    factorization::Any
    pole::ComplexF64
    stiff::Any
    pinned::Bool          # on the ridge δ = 0: gradient projected along it (see `retract`)
    factorizations::Int
    history::NamedTuple{(:value, :ω₀), Tuple{Vector{Float64}, Vector{ComplexF64}}}
    last::Any             # (p, solver, pole) of the last factorization; reused at the same p only
end
PoleObjective(c::CavityProblem; pinned = false) =
    PoleObjective(c, nothing, complex(NaN, NaN), nothing, pinned, 0, (value = Float64[], ω₀ = ComplexF64[]), nothing)

function (o::PoleObjective)(p::AbstractVector, g::AbstractVector)
    c = o.problem
    prob, design, b, ω = c.physics, c.design, c.source, c.ω
    ε = permittivity(design, p)
    last, o.last = o.last, nothing
    reuse = last !== nothing && last[1] == p
    if reuse
        S = last[2]
    else
        S = ShiftedSolver(prob, ε, ω; F = o.factorization)
        o.factorization = S.F
        o.factorizations += 1
    end
    ω̂, gω̂, x, (y, w) = reuse ? last[3] : source_pole(prob, ε, ω, b; solver = S)
    e = ω̂ - ω
    W = abs(e)
    ωc = ω + im * W
    u = x ./ norm(x)
    S.mode = (ω̂^2, u, _bilinear_mass(prob, ε, u, u))   # deflates the pole from the GMRES solve at ωc
    L, gε, _, v = ldos_gradient(prob, ε, ωc, b; solver = S, x0 = _krylov_guess(prob, ε, ω, ωc, b, x, y, w))
    λ = isreal(b) ? v : solve(S, ωc, conj(b))
    dz = 2ωc * _bilinear_mass(prob, ε, λ, v)          # ∂z/∂ω at ωc;  ∂L/∂W = Re(∂z/∂ω)
    gε = gε .+ real(dz) .* ((conj(e) / W) .* gω̂)        # δW = Re(conj(e)/W ⋅ δω̂₀)
    δ, Γ = real(e), -imag(ω̂)
    o.stiff = (design_vjp(design, p, gω̂), Γ^2 / (δ^2 + Γ^2)^2)
    L /= c.ldos_scale
    (isfinite(L) && L > 0) || throw(PrecisionLimitError(L, NaN))
    g .= design_vjp(design, p, gε ./ (c.ldos_scale * L))
    if o.pinned   # tangent to δ = 0; the stiff direction is then not in the problem
        _tangent!(g, o.stiff[1], p)
        o.stiff = nothing
    end
    o.pole = ω̂
    o.last = (copy(p), S, (ω̂, gω̂, x, (y, w)))
    push!(o.history.value, L)
    push!(o.history.ω₀, ω̂)
    log(L)
end

# Tangent gradient on the ridge with bounds: g − μd, where the scalar μ makes the box-clipped
# direction tangent, Σ dᵢ clip(gᵢ − μdᵢ) = 0 (clip: ≥ 0 at a lower bound, ≤ 0 at an upper
# one). That sum is monotone in μ, so bisection finds it; μ is then exact on the unclipped
# set. The optimizer holds exactly the pixels whose entry points outward of their bound, so a
# step along the rest leaves δ unchanged to first order. Without pixels at bounds this is the
# orthogonal projection g − (g⋅d / d⋅d) d.
function _tangent!(g, d, p)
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

# The best A(ωc)⁻¹b in span{x, y, w} (x = A⁻¹b, y = A⁻¹Mx, w = A⁻¹My at ω): with
# A(ωc) = A(ω) − ΔM, Δ = ωc² − ω², the images of x, y, w are b − ΔMx, Mx − ΔMy, My − ΔMw, so
# the least-squares fit costs three mass products and no solve. These are the first vectors
# of the Krylov space that GMRES would build; at moderate Q they already give A(ωc)⁻¹b to
# 1e-7 or better (at very high Q, x, y and w are nearly parallel and `solve` falls back).
function _krylov_guess(prob, ε, ω, ωc, b, x, y, w)
    Δ = ωc^2 - ω^2
    Mx, My, Mw = _mass_times(prob, ε, x), _mass_times(prob, ε, y), _mass_times(prob, ε, w)
    C = hcat(b .- Δ .* Mx, Mx .- Δ .* My, My .- Δ .* Mw)
    hcat(x, y, w) * (C \ b)
end

"""
    retract(o::PoleObjective, p; tol=0.1) -> p′

Newton's method on the detuning δ(p) = Re ω̂₀ − ω along its own gradient, restricted to the
pixels free to move (a pixel the step would push past a bound is held at it, so the step
stays an exact Newton step): the nearest point of the ridge δ = 0 (to `tol` linewidths).
Each step costs one factorization and the three pole solves; the evaluation at the returned
point reuses the last of them. Quadratic convergence; it also stops when a step fails to halve
|δ| (round-off); at most 20 steps.

Within `tol` linewidths of the ridge the objective is within O(tol²) of its ridge value, and
that is all the ridge-follower needs: at `tol = 0.1` a retraction is usually one Newton step,
where 10⁻⁶ took about three. Measured over 8 seeds × 3 cases (2D, 300 LUs), 3 seeds (3D,
1000 LUs) and 4 seeds × 3 problems (1D): equal or better everywhere, 1.5–4× higher LDOS at
equal LUs in 2D and 3D. Far looser fails: with no retraction the follower drifts off the ridge.
"""
function retract(o::PoleObjective, p::AbstractVector; tol = 0.1)
    c = o.problem
    prob, design, b, ω = c.physics, c.design, c.source, c.ω
    q = collect(Float64, p)
    δprev = Inf
    for _ in 1:20
        ε = permittivity(design, q)
        if o.last !== nothing && o.last[1] == q    # the point was just evaluated: reuse it
            S, pole = o.last[2], o.last[3]
        else
            S = ShiftedSolver(prob, ε, ω; F = o.factorization)
            o.factorization = S.F
            o.factorizations += 1
            pole = source_pole(prob, ε, ω, b; solver = S)
        end
        δ, Γ = real(pole[1]) - ω, -imag(pole[1])
        o.last = (copy(q), S, pole)
        # converged, or at round-off: Newton converges quadratically, so a step that does not
        # halve |δ| means δ is no longer resolved in double precision
        (abs(δ) <= tol * abs(Γ) || abs(δ) > abs(δprev) / 2) && break
        δprev = δ
        # minimum-norm Newton step on the free pixels; a pixel the step would push past a
        # bound is held there and the step recomputed without it (exact Newton on the rest)
        d = design_vjp(design, q, pole[2])
        free = (q .> 0 .|| δ .* d .> 0) .& (q .< 1 .|| δ .* d .< 0)
        any(free) || break
        while any(free)
            step = q .- (δ / sum(abs2, d[free])) .* (d .* free)
            out = free .& ((step .< 0) .| (step .> 1))
            any(out) || (q .= step; break)
            free .&= .!out
        end
    end
    q
end
