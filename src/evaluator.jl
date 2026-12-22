# Cavity problems and the pole-matched LDOS objective with its gradient.

"""
    CavityProblem(physics, design, source, ω; normalize=true, symmetry_reduction=true)

Everything needed to evaluate a cavity design:
`physics` (an [`AbstractResonanceProblem`](@ref)), a [`DesignRegion`](@ref), the source
vector `b`, and the target frequency `ω`. With `normalize=true` LDOS values are reported
as enhancements over the vacuum LDOS of the same source.

`source` is given on the full grid. For a [`SymmetryReduced`](@ref) `physics` it is stored
reduced (`Pᵀb`), and it must be symmetric. Any physics with a diagonal mass (scalar, TE,
acoustic, elastic, Maxwell) is reduced automatically (`symmetry_reduction=true`) when the
design region's symmetries leave the background invariant and the source has a parity (±1)
under each of them; vector fields transform as polar vectors.
"""
struct CavityProblem{P <: AbstractResonanceProblem, D <: DesignRegion, C <: Union{Nothing, Condensed}}
    physics::P
    design::D
    source::Vector{ComplexF64}
    ω::Float64
    ldos_scale::Float64
    condensed::C          # the same problem on the design's unknowns only, see `condense`
end
CavityProblem(physics::AbstractResonanceProblem, design::DesignRegion, source, ω, ldos_scale) =
    CavityProblem(physics, design, source, ω, ldos_scale, nothing)

"""
    condense(problem::CavityProblem; tol=1e-10) -> CavityProblem

The same problem with everything outside the design eliminated once ([`Condensed`](@ref)), so
that every step of the optimizers factorizes only the unknowns the design touches. Results
agree to about 1e-7 or better. The set-up costs about ten factorizations of the full problem
and as many solves per unknown on the rim of the design region.
"""
function condense(c::CavityProblem; tol::Real = 1e-10)
    q = Condensed(c.physics, c.design, c.ω, _transit_width(c.design), c.source; tol)
    CavityProblem(c.physics, c.design, c.source, c.ω, c.ldos_scale, q)
end

# The problem and source the pole solves run on
_working(c::CavityProblem) = _working(c, c.condensed)
_working(c, ::Nothing) = c.physics, c.source
_working(c, q::Condensed) = q, c.source[q.keep]
function CavityProblem(
    physics::AbstractResonanceProblem,
    design::DesignRegion,
    b,
    ω::Real;
    normalize::Bool = true,
    symmetry_reduction::Bool = true,
)
    b = ComplexF64.(vec(b))
    _check_outside_pml(physics, design, b, ω)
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

# The design and the source must lie in the physical region, never in the PML; closer than
# a quarter vacuum wavelength they couple to it evanescently, which is worth a warning.
function _check_outside_pml(physics, design, b, ω)
    d = vec(pml_distance(design.grid))
    sd = d[design.indices]
    any(<(0), sd) && throw(ArgumentError("the design region overlaps the PML"))
    w = _source_nodes(physics, b)
    ss = w === nothing ? Float64[] : d[w .> 0]
    any(<(0), ss) && throw(ArgumentError("the source lies in the PML"))
    gap = minimum([sd; ss]; init = Inf)
    gap < π / 2ω &&
        @warn "The design region or source is $(round(gap; sigdigits = 2)) from the PML, under a quarter wavelength ($(round(π / 2ω; sigdigits = 2)))."
    nothing
end

# Weight of the source on each grid node (nothing when the physics has no node map)
_source_nodes(physics, b) = length(b) == parameter_length(physics) ? abs.(b) : nothing
_source_nodes(physics::Elasticity2D, b) = abs.(b[1:2:end]) .+ abs.(b[2:2:end])
_source_nodes(physics::Maxwell3D, b) = transpose(physics.average) * abs.(b)
_source_nodes(physics::SymmetryReduced, b) = _source_nodes(physics.full, b)

# The physics restricted to the symmetric fields when the design's symmetries leave the
# background invariant and the source has a parity (±1) under each of them.
function _symmetry_reduced(physics::AbstractResonanceProblem, design, b)
    sym = design.symmetry
    (isempty(sym) || physics isa SymmetryReduced || !mass_matrix_is_diagonal(physics)) && return physics
    hasmethod(_orbits, Tuple{typeof(physics), Any, Any}) || return physics
    invariant(P, x) = norm(P * ((transpose(P) * x) ./ vec(sum(abs2, P; dims = 1))) - x) <= 1e-12 * norm(x)
    g = design.grid
    invariant(symmetry_map(g, trues(size(g)), sym), ComplexF64.(vec(design.ε_background))) || return physics
    parity(s) = something(findfirst(χ -> invariant(_orbits(physics, (s,), (χ,)), b), (1, -1)), 0)
    k = map(parity, sym)
    if any(iszero, k)
        @info "Solving on the full grid: the source has no parity under $(sym)."
        return physics
    end
    SymmetryReduced(physics, _orbits(physics, sym, map(i -> (1, -1)[i], k)))
end

# Signed orbit maps of the unknowns of each physics under grid symmetries with parities χ.
# Scalar node fields: x(image) = χ x.
function _orbits(physics::Union{ScalarHelmholtz, ScalarWave}, sym, χ)
    g = physics.grid
    cart, lin = CartesianIndices(size(g)), LinearIndices(size(g))
    signed_orbit_map(length(g), [i -> (lin[_image(s, cart[i], size(g))], c) for (s, c) in zip(sym, χ)])
end
# Displacements (interleaved ux, uy per node) are polar vectors: a mirror flips the normal
# component, C2 both, and C4 rotates them, (ux, uy) ↦ (−uy, ux) at the image node.
function _orbits(physics::Elasticity2D, sym, χ)
    g = physics.grid
    cart, lin = CartesianIndices(size(g)), LinearIndices(size(g))
    maps = map(zip(sym, χ)) do (s, c)
        function (i)
            node, comp = fld1(i, 2), mod1(i, 2)
            J = lin[_image(s, cart[node], size(g))]
            s === :c4 && return (2J - 2 + (3 - comp), c * (comp == 1 ? 1 : -1))
            flip = s === :c2 || (comp == 1 && s in (:mirror, :mirror_x)) || (comp == 2 && s === :mirror_y)
            (2J - 2 + comp, c * (flip ? -1 : 1))
        end
    end
    signed_orbit_map(system_size(physics), maps)
end
_orbits(physics::Maxwell3D, sym, χ) = edge_symmetry_map(physics, sym, χ)

"""
    CavityProblem(grid, design, source, ω; symmetry_reduction=true, kwargs...)

Convenience constructor using [`ScalarHelmholtz`](@ref) with the PML evaluated at `ω`.
If the design region has symmetries and the background permittivity and the source are
invariant under them, the problem is solved on the symmetric fields only
([`SymmetryReduced`](@ref)). That is exact for the LDOS of the source and its resonances, and
it makes every solve several times cheaper. Set `symmetry_reduction=false` to solve on the
full grid (same results up to round-off).
"""
CavityProblem(g::Grid, design::DesignRegion, b, ω::Real; kw...) =
    CavityProblem(ScalarHelmholtz(g; ω_pml = ω), design, b, ω; kw...)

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

The LDOS at `ω + iW`, `W = min(|ω̂₀ − ω|, Γ_t)`, with ω̂₀ the [`source_pole`](@ref): the LDOS
averaged over a Lorentzian as wide as the pole's distance from the target, but never wider than
`Γ_t = 1/(n D)`, the linewidth of a mode that lives one light transit of the design region
(`n = √Re ε_max`, `D` its largest extent). Broader "poles" are not cavity modes: with no
dominant mode (a random start) the one-pole estimate is arbitrary, even unphysical, and the
window then stays at `Γ_t`. On target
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
    window::Any           # factorization at the window frequency (condensed problems only)
    Γt::Float64           # widest window: the transit linewidth of the design region (`_transit_width`)
end
PoleObjective(c::CavityProblem; pinned = false) = PoleObjective(
    c,
    nothing,
    complex(NaN, NaN),
    nothing,
    pinned,
    0,
    (value = Float64[], ω₀ = ComplexF64[]),
    nothing,
    nothing,
    _transit_width(c.design),
)

# A solver for A(ωc) and its starting guess. The full problem refines from the factorization
# at ω; the condensed one is small enough to factorize again.
_window_solver(o, prob, S, ε, ωc, b, pole) = S, _krylov_guess(prob, ε, o.problem.ω, ωc, b, pole...)
function _window_solver(o, prob::Condensed, S, ε, ωc, b, pole)
    S = ShiftedSolver(prob, ε, ωc; F = o.window)
    o.window = S.F
    S, nothing
end

function (o::PoleObjective)(p::AbstractVector, g::AbstractVector)
    c = o.problem
    (prob, b), design, ω = _working(c), c.design, c.ω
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
    W = min(abs(e), o.Γt)    # never wider than the broadest mode the region can hold
    ωc = ω + im * W
    u = x ./ norm(x)
    S.mode = (ω̂^2, u, _bilinear_mass(prob, ε, u, u))   # deflates the pole from the GMRES solve at ωc
    Sc, x0 = _window_solver(o, prob, S, ε, ωc, b, (x, y, w))
    L, gε, _, v = ldos_gradient(prob, ε, ωc, b; solver = Sc, x0)
    λ = isreal(b) ? v : solve(Sc, ωc, conj(b))
    dz = 2ωc * _bilinear_mass(prob, ε, λ, v, ωc)      # ∂z/∂ω at ωc;  ∂L/∂W = Re(∂z/∂ω)
    abs(e) < o.Γt && (gε = gε .+ real(dz) .* ((conj(e) / W) .* gω̂))   # δW = Re(conj(e)/W ⋅ δω̂₀)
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

# The widest linewidth a mode of the design region can have: Γ_t = 1/(n D), the inverse time light
# takes to cross it (n = √Re ε_max, D the region's largest extent; c = 1). A cavity mode lives
# longer than one transit, 2/Γ > n D, i.e. Γ < Γ_t, or Q > ω n D / 2. Anything broader is the
# background's response to the source (or, with no dominant mode, an artifact of the one-pole
# fit, which can then even land in the upper half plane).
function _transit_width(d::DesignRegion)
    cart = CartesianIndices(size(d.grid))[d.indices]
    D = maximum(
        (maximum(I[a] for I in cart) - minimum(I[a] for I in cart) + 1) * d.grid.h[a] for a in eachindex(d.grid.h)
    )
    1 / (sqrt(real(d.ε_max)) * D)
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
    (prob, b), design, ω = _working(c), c.design, c.ω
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
        free0 = copy(free)
        while any(free)
            step = q .- (δ / sum(abs2, d[free])) .* (d .* free)
            out = free .& ((step .< 0) .| (step .> 1))
            any(out) || (q .= step; break)
            free .&= .!out
        end
        # every pixel hit a bound: take the clamped step over the first free set instead of
        # leaving q unmoved (the halving test above still guards it)
        any(free) || (q .= clamp.(q .- (δ / sum(abs2, d[free0])) .* (d .* free0), 0, 1))
    end
    q
end
