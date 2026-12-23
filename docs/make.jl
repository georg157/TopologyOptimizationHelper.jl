# Builds the website into docs/build; on GitHub, a push to main also publishes it.
#     make docs
using Documenter, Uriel

# every exported name needs an entry on the Reference page
reference = readlines(joinpath(@__DIR__, "src", "reference.md"))
missing_names = setdiff(string.(names(Uriel)), reference, ["Uriel"])
isempty(missing_names) || error("add to docs/src/reference.md: ", join(missing_names, ", "))

makedocs(;
    sitename = "Uriel.jl",
    authors = "George Shaker",
    modules = [Uriel],
    checkdocs = :none, # it would ask for every module and internal function
    pages = [
        "Home" => "index.md",
        "Introduction" => "introduction.md",
        "Algorithms" => "algorithms.md",
        "Tutorials" => ["A 2D cavity" => "tutorials/cavity.md", "Common tasks" => "tutorials/tasks.md"],
        "Reference" => "reference.md",
        "Citing" => "citing.md",
    ],
)
deploydocs(; repo = "github.com/georg157/Uriel.jl", devbranch = "main")
