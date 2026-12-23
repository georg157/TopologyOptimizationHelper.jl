# Architecture rules, checked by test/test_architecture.jl, `julia cli.jl check` and CI.
# Uses only Base, so it runs without the package environment:
#     julia test/architecture.jl            # prints violations, exit code 1 if any
#
# Rule 1 (no cycles): the file-level dependency graph of src/ is acyclic. File f depends on
#   file g when f uses a name first defined in g (adding methods to g's function counts).
#   Any direction is allowed; a cycle is not. Between folders Julia itself enforces this: each
#   folder is a module, and a module can only use modules loaded before it.
# Rule 2 (docs tree): every documented directory has a README.md and a CLAUDE.md. Each
#   CLAUDE.md links up (↑) to its parent's CLAUDE.md, every ↓ link resolves, and each
#   child is linked down from its parent. Up and down links must agree, so the guides form
#   a tree with no cycles.
# Rule 3 (boundaries): no plotting package in [deps]; src/ includes nothing outside src/.
module Architecture

const ROOT = normpath(joinpath(@__DIR__, ".."))
const SRC = joinpath(ROOT, "src")
const MAIN = joinpath(SRC, "TopologyOptimizationHelper.jl")

# Directories that must carry both a README.md and a CLAUDE.md, and their parent guide. `ext/`
# is not one: it holds a stub that includes src/solve/pardiso.jl.
const DOC_DIRS = Dict(
    "src" => "",
    "test" => "",
    "test/typecheck" => "test",
    "docs" => "",
    "examples" => "",
    "benchmark" => "",
    "proofs" => "",
    "src/grid" => "src",
    "src/waves" => "src",
    "src/design" => "src",
    "src/design/ssp" => "src/design",
    "src/solve" => "src",
    "src/optimize" => "src",
    "src/bounds" => "src",
)

# ---------------------------------------------------------------- rule 1: no cycles

"""
Files under src/ in load order, relative to src/: each folder's entry file, then the files it
`include`s.
"""
function include_order(file = basename(MAIN))
    files = String[]
    for m in eachmatch(r"^\s*include\(\"([^\"]+)\"\)"m, read(joinpath(SRC, file), String))
        path = normpath(joinpath(dirname(file), m.captures[1]))
        push!(files, path)
        append!(files, include_order(path))
    end
    return files
end

parse_file(path) = Meta.parseall(read(path, String); filename = path)

_strip(x) = x isa Expr && x.head in (:(::), :where, :curly, :(<:)) ? _strip(x.args[1]) : x

"Name a definition binds at top level, or `nothing`."
function _defined_name(ex)
    ex isa Expr || return nothing
    h = ex.head
    if h === :macrocall && !isempty(ex.args) && ex.args[1] isa GlobalRef && ex.args[1].name === Symbol("@doc")
        return _defined_name(ex.args[end])
    elseif h === :macrocall
        return _defined_name(ex.args[end])
    elseif h in (:const, :global)
        return _defined_name(ex.args[1])
    elseif h === :struct
        n = _strip(ex.args[2])
        return n isa Symbol ? n : nothing
    elseif h in (:abstract, :primitive)
        n = _strip(ex.args[1])
        return n isa Symbol ? n : nothing
    elseif h === :macro
        n = ex.args[1].args[1]
        return Symbol("@", n)
    elseif h in (:function, :(=))
        lhs = _strip(ex.args[1])
        lhs isa Symbol && return lhs
        if lhs isa Expr && lhs.head === :call
            f = _strip(lhs.args[1])
            f isa Symbol && return f
            # `(T::Type)(...)` or `Base.f(...)`: methods on other owners
            return nothing
        end
        if lhs isa Expr && lhs.head === :tuple
            return nothing
        end
    end
    return nothing
end

"Top-level names first defined by each file, as Dict(name => file index)."
function owners(files, dir = SRC)
    owner = Dict{Symbol, Int}()
    for (i, f) in enumerate(files)
        for ex in parse_file(joinpath(dir, f)).args
            n = _defined_name(ex)
            n === nothing || haskey(owner, n) || (owner[n] = i)
            # `struct` fields and nested consts in `begin` blocks
            if ex isa Expr && ex.head === :block
                for e in ex.args
                    m = _defined_name(e)
                    m === nothing || haskey(owner, m) || (owner[m] = i)
                end
            end
        end
    end
    return owner
end

# Names bound locally anywhere in an expression: arguments, assignments, loop variables,
# keyword parameters. A local with the same name as a later file's global is not a use of it.
function _locals!(acc, ex)
    ex isa Expr || return acc
    h = ex.head
    if h in (:(=), :local, :for, :let, :(->), :function, :do, :generator, :kw, :parameters)
        for a in (h === :generator ? ex.args[2:end] : ex.args[1:1])
            _binders!(acc, a, h)
        end
        if h in (:function, :(=)) && ex.args[1] isa Expr && ex.args[1].head in (:call, :where)
            call = ex.args[1]
            while call isa Expr && call.head === :where
                call = call.args[1]
            end
            call isa Expr && call.head === :call && foreach(a -> _binders!(acc, a, :arg), call.args[2:end])
        end
    end
    foreach(a -> _locals!(acc, a), ex.args)
    return acc
end

function _binders!(acc, a, ctx)
    if a isa Symbol
        push!(acc, a)
    elseif a isa Expr
        if a.head in (:(::), :kw, :(=)) && !isempty(a.args)
            _binders!(acc, a.args[1], ctx)
        elseif a.head in (:tuple, :parameters, :block, :(...))
            foreach(x -> _binders!(acc, x, ctx), a.args)
        elseif a.head === :call && ctx in (:(=), :function)
            foreach(x -> _binders!(acc, x, ctx), a.args[2:end])
        end
    end
    return acc
end

# Symbols referenced as values, ignoring field names, keyword names and quoted symbols.
function _uses!(acc, ex)
    if ex isa Symbol
        push!(acc, ex)
    elseif ex isa Expr
        h = ex.head
        if h === :.
            _uses!(acc, ex.args[1])               # `a.b`: only `a` is a use
        elseif h === :kw
            _uses!(acc, ex.args[2])               # `f(; name = value)`
        elseif h === :quote || h === :inert
        elseif h === :macrocall
            push!(acc, ex.args[1] isa Symbol ? ex.args[1] : :__)
            foreach(a -> _uses!(acc, a), ex.args[3:end])
        else
            foreach(a -> _uses!(acc, a), ex.args)
        end
    end
    return acc
end

"""
    dependency_graph(; dir = SRC, files = include_order()) -> Dict{String,Vector{String}}

File-level dependencies: `f => [g, ...]` when `f` uses a name first defined in `g`. Names
bound locally in `f` (arguments, assignments, loop variables) are not uses.
"""
function dependency_graph(; dir = SRC, files = include_order())
    owner = owners(files, dir)
    deps = Dict{String, Vector{String}}()
    for (i, f) in enumerate(files)
        ast = parse_file(joinpath(dir, f))
        locals = _locals!(Set{Symbol}(), ast)
        js = Set{Int}()
        for n in _uses!(Set{Symbol}(), ast)
            j = get(owner, n, 0)
            j != 0 && j != i && !(n in locals) && push!(js, j)
        end
        deps[f] = [files[j] for j in sort!(collect(js))]
    end
    return deps
end

"""
    cycle_violations(; dir = SRC, files = include_order()) -> Vector{String}

Dependency cycles between src files, one message per cycle found (depth-first search). Any
direction is allowed as long as the files form a directed acyclic graph.
"""
function cycle_violations(; dir = SRC, files = include_order())
    deps = dependency_graph(; dir, files)
    state = Dict(f => 0 for f in files)          # 0 new, 1 on the stack, 2 done
    stack = String[]
    out = String[]
    function visit(f)
        state[f] = 1
        push!(stack, f)
        for g in deps[f]
            if state[g] == 1
                cyc = [stack[findfirst(==(g), stack):end]; g]
                push!(out, "dependency cycle: " * join(("src/" * x for x in cyc), " → "))
            elseif state[g] == 0
                visit(g)
            end
        end
        pop!(stack)
        state[f] = 2
    end
    foreach(f -> state[f] == 0 && visit(f), files)
    return out
end

# ---------------------------------------------------------------- rule 2: docs tree

_links(text) = [m.captures[1] for m in eachmatch(r"\]\(([^)\s#]+)(?:#[^)]*)?\)", text)]
_arrow_links(text, arrow) =
    [m.captures[1] for m in eachmatch(Regex("(?<!" * arrow * ")" * arrow * "\\s*\\[[^\\]]*\\]\\(([^)]+)\\)"), text)]

"""
    docs_violations(; root = ROOT) -> Vector{String}

Missing README/CLAUDE files, broken relative links, and guides whose ↑/↓ links do not form
the directory tree.
"""
function docs_violations(; root = ROOT, dirs = DOC_DIRS)
    out = String[]
    guide(d) = isempty(d) ? "CLAUDE.md" : "$d/CLAUDE.md"
    for d in sort!(collect(keys(dirs)))
        for f in ("README.md", "CLAUDE.md")
            isfile(joinpath(root, d, f)) || push!(out, "$d/ has no $f")
        end
    end
    isfile(joinpath(root, ".github", "README.md")) &&
        push!(out, ".github/README.md would replace the root README on GitHub's front page")
    # every relative link in every guide and README resolves
    for d in ["", keys(dirs)...], f in ("README.md", "CLAUDE.md")
        path = joinpath(root, d, f)
        isfile(path) || continue
        for l in _links(read(path, String))
            occursin(r"^[a-z]+:", l) && continue
            ispath(normpath(joinpath(root, d, l))) || push!(out, "$(joinpath(d, f)) links to missing $l")
        end
    end
    # up links point to the parent guide; parents link down to every child
    for (d, parent) in dirs
        path = joinpath(root, d, "CLAUDE.md")
        isfile(path) || continue
        ups = [normpath(joinpath(d, l)) for l in _arrow_links(read(path, String), "↑")]
        ups == [guide(parent)] || push!(out, "$d/CLAUDE.md must link ↑ to $(guide(parent)) only (has $ups)")
        ppath = joinpath(root, parent, "CLAUDE.md")
        isfile(ppath) || continue
        downs = [normpath(joinpath(parent, l)) for l in _links(read(ppath, String))]
        guide(d) in downs || push!(out, "$(guide(parent)) does not link down to $(guide(d))")
    end
    return out
end

# ---------------------------------------------------------------- rule 3: core boundaries

const PLOTTING = r"^(Plots|Makie|CairoMakie|GLMakie|WGLMakie|PyPlot|PythonPlot|Gadfly|UnicodePlots)$"

"""
    boundary_violations(; root = ROOT) -> Vector{String}

Plotting packages in `[deps]`, or `src/` reaching into files outside `src/`.
"""
function boundary_violations(; root = ROOT)
    out = String[]
    deps = match(r"\[deps\]\n(.*?)(\n\[|\z)"s, read(joinpath(root, "Project.toml"), String))
    for m in eachmatch(r"^(\w+)\s*="m, deps === nothing ? "" : deps.captures[1])
        occursin(PLOTTING, m.captures[1]) && push!(out, "Project.toml: plotting package $(m.captures[1]) in [deps]")
    end
    for (dir, _, names) in walkdir(joinpath(root, "src")), name in names
        endswith(name, ".jl") || continue
        f = relpath(joinpath(dir, name), joinpath(root, "src"))
        for m in eachmatch(r"include\(\"([^\"]+)\"\)", read(joinpath(dir, name), String))
            startswith(normpath(joinpath(dir, m.captures[1])), joinpath(root, "src")) ||
                push!(out, "src/$f includes $(m.captures[1]) from outside src/")
        end
    end
    return out
end

violations() = [cycle_violations(); docs_violations(); boundary_violations()]

end # module Architecture

if abspath(PROGRAM_FILE) == @__FILE__
    v = Architecture.violations()
    foreach(x -> println(stderr, "architecture: ", x), v)
    isempty(v) || exit(1)
    println("architecture: OK")
end
