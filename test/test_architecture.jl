# Layering of src/ (no upward references, hence no cycles) and the README/CLAUDE.md tree.
# The rules are in test/architecture.jl, which also runs standalone in the pre-commit hook.
include(joinpath(@__DIR__, "architecture.jl"))

@testset "src layering (include order is a strict stack)" begin
    @test Architecture.include_order() ==
          ["grid.jl", "physics.jl", "design.jl", "solve.jl", "optimize.jl", "bounds.jl", "references.jl"]
    @test isempty(Architecture.layering_violations())
end

@testset "docs tree (README + CLAUDE.md per directory, ↑/↓ links form a tree)" begin
    @test isempty(Architecture.docs_violations())
end

@testset "core boundaries (no plotting deps, src self-contained)" begin
    @test isempty(Architecture.boundary_violations())
end

@testset "checker catches an upward reference" begin
    mktempdir() do dir
        for f in Architecture.include_order()
            cp(joinpath(Architecture.SRC, f), joinpath(dir, f))
        end
        open(io -> println(io, "_probe() = optimize_cavity(nothing, nothing)"), joinpath(dir, "grid.jl"), "a")
        v = Architecture.layering_violations(; dir)
        @test v == ["src/grid.jl uses `optimize_cavity`, defined later in src/optimize.jl"]
    end
end
