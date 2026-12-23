# Formats the repository, or only the files given, by the rules in .JuliaFormatter.toml.
#     julia --project=test/lint test/lint/fmt.jl [--check] [FILES]
# With --check nothing is written: it lists the files that need formatting and exits with code 1.
using JuliaFormatter

check = "--check" in ARGS
files = filter(!=("--check"), ARGS)
if isempty(files)
    files = filter(f -> endswith(f, ".jl"), readlines(`git ls-files --cached --others --exclude-standard`))
end
# verbatim copies of the published code, and files deleted but not yet committed
files = filter(f -> isfile(f) && !(f in ("benchmark/legacy.jl", "test/legacy_reference.jl")), files)
changed = filter(f -> !format(f; overwrite = !check), files)
foreach(f -> println(check ? "needs formatting: " : "formatted: ", f), changed)
if check && !isempty(changed)
    println("Run: make fmt")
    exit(1)
end
