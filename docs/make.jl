# Builds the website into docs/build; on GitHub, a push to main also publishes it.
#     julia cli.jl docs
using Documenter, TopologyOptimizationHelper

# the list of dropped variants is kept once, next to the code it is about
readme = read(joinpath(@__DIR__, "..", "src", "optimize", "README.md"), String)
failed = split(readme, "## What did not work")[2]
write(joinpath(@__DIR__, "src", "notes.md"), "# What did not work\n" * failed)

makedocs(;
    sitename = "TopologyOptimizationHelper.jl",
    authors = "George Shaker",
    modules = [TopologyOptimizationHelper],
    checkdocs = :exports,
    pages = [
        "Home" => "index.md",
        "Introduction" => "introduction.md",
        "Algorithms" => ["Methods" => "algorithms.md", "What did not work" => "notes.md"],
        "Tutorials" => ["A 2D cavity" => "tutorials/cavity.md", "Common tasks" => "tutorials/tasks.md"],
        "Reference" => ["Exported functions" => "reference.md", "Internal functions" => "internals.md"],
        "Citing" => "citing.md",
    ],
)
deploydocs(; repo = "github.com/georg157/TopologyOptimizationHelper.jl", devbranch = "main")
