# src/ file dependencies form a graph with no cycles; the README/CLAUDE.md tree; no plotting
# dependency. The rules are in test/architecture.jl, which also runs standalone.
include(joinpath(@__DIR__, "architecture.jl"))

@testset "architecture" begin
    @test isempty(Architecture.cycle_violations())
    @test isempty(Architecture.docs_violations())
    @test isempty(Architecture.boundary_violations())
end
