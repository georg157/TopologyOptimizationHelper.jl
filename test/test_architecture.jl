# src/ file dependencies form a graph with no cycles; the README/CLAUDE.md tree.
# The rules are in test/architecture.jl, which also runs on its own in `julia cli.jl check`.
include(joinpath(@__DIR__, "architecture.jl"))

@testset "src dependencies have no cycles" begin
    @test isempty(Architecture.cycle_violations())
end

@testset "docs tree (README + CLAUDE.md per directory, ↑/↓ links form a tree)" begin
    @test isempty(Architecture.docs_violations())
end

@testset "core boundaries (no plotting deps, src self-contained)" begin
    @test isempty(Architecture.boundary_violations())
end

@testset "checker: forward references are fine, cycles are caught" begin
    mktempdir() do dir
        files = Architecture.include_order()
        for f in files
            mkpath(dirname(joinpath(dir, f)))
            cp(joinpath(Architecture.SRC, f), joinpath(dir, f))
        end
        # solve/pole.jl → solve/resonance.jl: a forward reference, no cycle
        open(io -> println(io, "_probe1() = resonance(nothing, nothing, nothing)"), joinpath(dir, "solve/pole.jl"), "a")
        @test "solve/resonance.jl" in Architecture.dependency_graph(; dir)["solve/pole.jl"]
        @test isempty(Architecture.cycle_violations(; dir))
        # grid.jl → gray.jl closes a cycle (gray.jl already depends on grid.jl via problem.jl)
        open(io -> println(io, "_probe2() = optimize_gray(nothing, nothing)"), joinpath(dir, "grid/grid.jl"), "a")
        v = Architecture.cycle_violations(; dir)
        @test length(v) >= 1 && all(x -> occursin("src/grid/grid.jl", x) && occursin("src/optimize/gray.jl", x), v)
    end
end
