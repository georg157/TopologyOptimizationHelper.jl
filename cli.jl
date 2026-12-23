# Every command of this repository:    julia cli.jl <command>
const HELP = """
julia cli.jl test                 all tests and lint
julia cli.jl check                formatting, folder rules and types (what CI checks besides the tests)
julia cli.jl format               format the code
julia cli.jl docs                 build the website into docs/build
julia cli.jl example NAME         run examples/NAME.jl, e.g. cavity_2d
julia cli.jl bench NAME [ARGS]    run benchmark/NAME.jl, e.g. pipeline binary off 1 30 1000
"""
cd(@__DIR__)

jl(args...) = run(`$(Base.julia_cmd()) --startup-file=no $args`)
# a script in an environment that uses this copy of the package
function script(env, file, args...)
    jl("--project=$env", "-e", "using Pkg; Pkg.develop(path=\".\"); Pkg.instantiate()")
    jl("--project=$env", file, args...)
end
const FORMAT = "using Pkg; Pkg.activate(temp=true); Pkg.add(name=\"JuliaFormatter\", version=\"1\"); using JuliaFormatter; "

function main(command = "help", args...)
    if command == "test"
        jl("--project=.", "-e", "using Pkg; Pkg.test()")
    elseif command == "check"
        jl("-e", FORMAT * "format(\".\"; overwrite=false) || exit(1)")
        jl("test/architecture.jl")
        script("test/typecheck", "test/typecheck/jet.jl")
    elseif command == "format"
        jl("-e", FORMAT * "format(\".\")")
    elseif command == "docs"
        script("docs", "docs/make.jl")
    elseif command == "example" && length(args) == 1
        script("examples", "examples/$(args[1]).jl")
    elseif command == "bench" && !isempty(args)
        script("benchmark", "benchmark/$(args[1]).jl", args[2:end]...)
    else
        print(HELP)
        command == "help" || exit(2)
    end
end
main(ARGS...)
