# Builds the website into docs/build; on GitHub, a push to main also publishes it.
#     make docs
using Documenter, Uriel

# every exported name needs an entry on a Reference page
reference = mapreduce(readlines, vcat, readdir(joinpath(@__DIR__, "src", "reference"); join = true))
missing_names = setdiff(string.(names(Uriel)), reference, ["Uriel"])
isempty(missing_names) || error("add to docs/src/reference/: ", join(missing_names, ", "))

makedocs(;
    sitename = "Uriel.jl",
    authors = "George Shaker",
    modules = [Uriel],
    format = Documenter.HTML(; assets = ["assets/style.css"]),
    checkdocs = :none, # it would ask for every module and internal function
    pages = [
        "Home" => "index.md",
        "Introduction" => "introduction.md",
        "Algorithms" => "algorithms.md",
        "Tutorials" => ["A 2D cavity" => "tutorials/cavity.md", "Common tasks" => "tutorials/tasks.md"],
        "Reference" => [
            "Overview" => "reference.md",
            "Grid, regions and sources" => "reference/setup.md",
            "Wave equations" => "reference/waves.md",
            "Designs and optimization" => "reference/optimization.md",
            "Analysis and solvers" => "reference/analysis.md",
        ],
        "Citing" => "citing.md",
    ],
)
deploydocs(; repo = "github.com/georg157/Uriel.jl", devbranch = "main")
