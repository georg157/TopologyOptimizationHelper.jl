# Compiles the package at installation instead of in the first calls of every session, by running small problems.
using PrecompileTools: @compile_workload, @setup_workload

# `symmetry`: with and without, because the reduced problem has a type of its own
function _small_run(physics::Waves.AbstractResonanceProblem, source, size; symmetry = (), ε_min = 1, ε_max = 6 + 1e-4im)
    grid = physics.grid
    design = DesignRegion(
        grid,
        box_mask(grid, size);
        ε_min,
        ε_max,
        filter_radius = 0.2,
        projection = TanhProjection(8.0),
        symmetry,
    )
    problem = CavityProblem(physics, design, source, 2π)
    p = collect(range(0.4, 0.6; length = length(design)))
    optimize_binary(problem, p; maxeval = 30)
    optimize_gray(problem, p; maxeval = 2)
    ε, ω = permittivity(design, p), 2π
    ldos(physics, ε, ω, source)
    resonance(physics, ε, ω)
end

@setup_workload begin
    @compile_workload try
        g1, g2 = Grid(1.5; resolution = 10), Grid((1.2, 1.2); resolution = 8)
        g3 = Grid((1.0, 1.0, 1.0); resolution = 5, dpml = 0.4)
        ω_pml = 2π
        _small_run(ScalarHelmholtz(g1; ω_pml), point_source(g1, 0.75), 0.9; symmetry = :mirror)
        _small_run(ScalarHelmholtz(g2; ω_pml), point_source(g2, (0.6, 0.5)), (0.65, 0.65); symmetry = :mirror_x)
        _small_run(ScalarHelmholtz(g2; ω_pml), point_source(g2, (0.6, 0.5)), (0.65, 0.65))
        mirrors = (:mirror_x, :mirror_y, :mirror_z)
        _small_run(ScalarHelmholtz(g3; ω_pml), point_source(g3, center(g3)), (0.5, 0.5, 0.5); symmetry = mirrors)
        maxwell = Maxwell3D(g3; ω_pml)
        _small_run(maxwell, dipole_source(maxwell, center(g3), 3), (0.5, 0.5, 0.5); symmetry = mirrors)
        _small_run(TEHelmholtz(g2; ω_pml), point_source(g2, (0.6, 0.5)), (0.65, 0.65); symmetry = :mirror_x)
    catch e      # must never stop the installation: whatever is missing is compiled at its first use
        @debug "precompilation workload stopped" exception = e
    end
end
