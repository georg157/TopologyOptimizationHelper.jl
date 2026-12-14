# Old (paper-v1) vs. new implementation on the paper's configurations.
#
#   julia --project=paper paper/compare_legacy.jl            # quick budgets
#   EVALS_SCALE=10 julia --project=paper paper/compare_legacy.jl   # closer to the paper
#
# Prints a table of LDOS enhancement, ω₀, Q and seconds per evaluation for each pair.
# The legacy code is benchmark/legacy.jl (a verbatim copy of src/ at tag paper-v1).

using TopologyOptimizationHelper, Printf, LinearAlgebra, SparseArrays
include(joinpath(@__DIR__, "..", "benchmark", "legacy.jl"))
const S = parse(Float64, get(ENV, "EVALS_SCALE", "1"))
ev(n) = max(1, round(Int, n * S))

rows = Any[]
row(name, impl, L, ω₀, secs, n) = push!(rows, (name, impl, L, ω₀, -real(ω₀) / 2imag(ω₀), secs / n))
quiet(f) = redirect_stdout(f, devnull)          # the legacy code @show's a lot

# ---------------------------------------------------------------- 1D (base_1d_results)
L1, res1, ω = 5.0, 50, 2π
g = Grid(L1; resolution = res1)
n = length(g)
b = point_source(g, nearest_index(g, center(g)) == CartesianIndex(n ÷ 2) ? center(g) : CartesianIndex(n ÷ 2))
b_old = zeros(n);
b_old[n ÷ 2] = 1;
@assert real.(b) == b_old
A_vac, _ = Legacy.Maxwell1d(L1, ones(n), ω; resolution = res1)
L_vac = -imag((A_vac \ b_old)' * b_old)

# (a) plain LDOS at ω from vacuum, CCSA, 200 evals
N = ev(200)
t = @elapsed (L_old, ε_old, _, om_old, _) =
    quiet(() -> Legacy.LDOS_Optimize(L1, ones(n), ω, b_old; resolution = res1, ftol = 0, max_eval = N))
row("1D LDOS(ω), CCSA", "paper-v1", L_old / L_vac, om_old[end], t, N)
d = DesignRegion(g, box_mask(g, L1); ε_min = 1, ε_max = 12)
c = CavityProblem(g, d, b, ω)
t = @elapsed r = optimize_cavity(
    c,
    zeros(length(d));
    objective = :fixed_frequency_ldos,
    constraint = :none,
    algorithm = :CCSAQ,
    logscale = false,
    maxeval = N,
)
row("1D LDOS(ω), CCSA", "new", r.value, r.resonance.ω, t, N)

# (b) modified LDOS from (a), inequality Re ω₀ ≥ ω (paper), 1000 evals
N = ev(1000)
t = @elapsed (M_old, _, _, mom_old, _) =
    quiet(() -> Legacy.mod_LDOS_Optimize(L1, ε_old, ω, b_old, b_old; resolution = res1, ftol = 0, max_eval = N))
row("1D mod-LDOS, Re ω₀ ≥ ω", "paper-v1", M_old / L_vac, mom_old[end], t, N)
p_a = density_from_permittivity(d, ComplexF64.(ε_old))
t = @elapsed r =
    optimize_cavity(c, p_a; constraint = :above, algorithm = :CCSAQ, mode = :nearest, logscale = false, maxeval = N)
row("1D mod-LDOS, Re ω₀ ≥ ω", "new (same formulation)", r.value, r.resonance.ω, t, N)
t = @elapsed r = optimize_cavity(c, p_a; constraint = :equality, maxeval = N)
row("1D mod-LDOS, Re ω₀ = ω", "new (AL + CCSAQ, log)", r.value, r.resonance.ω, t, N)

εfp = ComplexF64[fabry_perot_permittivity(L1, x) for x in coordinates(g)[1]]
rfp = resonance(c.physics, εfp, ω)
push!(
    rows,
    (
        "1D Fabry–Pérot reference",
        "analytic design",
        ldos(c.physics, εfp, real(rfp.ω), b) / L_vac,
        rfp.ω,
        quality_factor(rfp),
        NaN,
    ),
)

# ---------------------------------------------------------------- 2D (pengning.jl, reduced)
Lx = Ly = 4.0
res2 = parse(Int, get(ENV, "RES2D", "20"))
g2 = Grid((Lx, Ly); resolution = res2)
nx, ny = size(g2)
offset = -round(Int, res2 * (0.2 + 1.5))
b2_old = zeros(ny, nx);
b2_old[ny ÷ 2 + offset, nx ÷ 2] = 1;           # legacy layout [y, x]
b2 = vec(permutedims(b2_old))                                    # new layout [x, y]
A2_vac, _, _ = Legacy.Maxwell2d(Lx, Ly, ones(ny, nx), ω; resolution = res2)
L2_vac = -imag((A2_vac \ vec(b2_old))' * vec(b2_old))
N = ev(100)
ρ0 = zeros(ny, nx)
t = @elapsed (L2_old, ε2_old, _, om2_old, _, _) = quiet(
    () -> Legacy.LDOS_Optimize2d(
        Lx,
        Ly,
        ρ0,
        ω,
        b2_old;
        resolution = res2,
        ftol = 0,
        max_eval = N,
        design_dimensions = (3, 3),
        mat_loss = 1e-4,
        max_mat = 5,
    ),
)
row("2D LDOS(ω), CCSA (ρ, ε=1+5ρ)", "paper-v1 (PML & ∂ε/∂ρ bugs)", L2_old / L2_vac, om2_old[end], t, N)
d2 = DesignRegion(g2, box_mask(g2, (3.0, 3.0)); ε_min = 1, ε_max = 6 + 1e-4im)
c2 = CavityProblem(g2, d2, b2, ω)
t = @elapsed r2 = optimize_cavity(
    c2,
    zeros(length(d2));
    objective = :fixed_frequency_ldos,
    constraint = :none,
    algorithm = :CCSAQ,
    logscale = false,
    maxeval = N,
)
row("2D LDOS(ω), CCSA (ρ, ε=1+5ρ)", "new", r2.value, r2.resonance.ω, t, N)

ρ_init_old = real.(ε2_old .- 1) ./ 5
N = ev(100)
t = @elapsed (M2_old, _, _, mom2_old, _, _) = quiet(
    () -> Legacy.mod_LDOS_Optimize2d(
        Lx,
        Ly,
        ρ_init_old,
        ω,
        b2_old,
        vec(b2_old);
        resolution = res2,
        ftol = 0,
        max_eval = N,
        design_dimensions = (3, 3),
        mat_loss = 1e-4,
        max_mat = 5,
    ),
)
row("2D mod-LDOS, Re ω₀ ≥ ω", "paper-v1 (PML & ∂ε/∂ρ bugs)", M2_old / L2_vac, mom2_old[end], t, N)
t = @elapsed r3 = optimize_cavity(c2, r2.p; constraint = :equality, maxeval = N)
row("2D mod-LDOS, Re ω₀ = ω", "new (AL + CCSAQ, log)", r3.value, r3.resonance.ω, t, N)

# ---------------------------------------------------------------- report
@printf("\n%-32s %-30s %12s %22s %12s %10s\n", "case", "implementation", "LDOS/LDOS₀", "ω₀", "Q", "s/eval")
for (name, impl, Lv, ω₀, Q, spe) in rows
    @printf("%-32s %-30s %12.4g %22s %12.4g %10.4f\n", name, impl, Lv, string(round(ω₀; sigdigits = 7)), Q, spe)
end
