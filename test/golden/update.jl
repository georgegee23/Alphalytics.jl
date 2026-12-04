# Regenerate the golden data from the Python package (REWRITE_PLAN.md, section 8).
#
#     ALPHALYTICS_PYTHON=<python that imports alphalytics> julia test/golden/update.jl
#
# Runs parity/parity.py into a temporary folder, replaces test/golden/inputs and
# test/golden/expected with its output (line endings normalised to LF), records
# the Python package's commit in test/golden/SOURCE.toml, and prints the cases
# that were added, removed or changed. Review that list, then commit it with
# the change that caused it.

using Dates, TOML

const GOLDEN = @__DIR__
const ROOT = dirname(dirname(GOLDEN))
const PYTHON = get(ENV, "ALPHALYTICS_PYTHON", "python")

readlf(path) = replace(read(path, String), "\r\n" => "\n")

function snapshot(dir)
    isdir(dir) || return Dict{String,String}()
    return Dict(f => readlf(joinpath(dir, f)) for f in readdir(dir) if endswith(f, ".csv"))
end

"""The commit of the Python package's repository, and whether its tracked files have changes."""
function python_source()
    script = "import alphalytics, os; print(os.path.dirname(os.path.dirname(os.path.abspath(alphalytics.__file__))))"
    repo = strip(read(`$PYTHON -c $script`, String))
    commit = try
        strip(read(`git -C $repo rev-parse HEAD`, String))
    catch
        "unknown"
    end
    dirty = try
        !isempty(strip(read(`git -C $repo status --porcelain --untracked-files=no`, String)))
    catch
        false
    end
    return commit, dirty
end

function main()
    tmp = mktempdir()
    run(`$PYTHON $(joinpath(ROOT, "parity", "parity.py")) $tmp`)
    changes = String[]
    for sub in ("inputs", "expected")
        old = snapshot(joinpath(GOLDEN, sub))
        new = snapshot(joinpath(tmp, sub))
        isempty(new) && error("parity.py wrote no $sub; nothing was replaced")
        for f in sort!(collect(union(keys(old), keys(new))))
            if !haskey(old, f)
                push!(changes, "added    $sub/$f")
            elseif !haskey(new, f)
                push!(changes, "removed  $sub/$f")
            elseif old[f] != new[f]
                push!(changes, "changed  $sub/$f")
            end
        end
        dest = joinpath(GOLDEN, sub)
        rm(dest; force=true, recursive=true)
        mkpath(dest)
        for (f, text) in new
            write(joinpath(dest, f), text)
        end
    end
    commit, dirty = python_source()
    open(joinpath(GOLDEN, "SOURCE.toml"), "w") do io
        return TOML.print(
            io,
            Dict(
                "python_commit" => commit,
                "python_dirty" => dirty,
                "generated" => string(today()),
            ),
        )
    end
    dirty &&
        @warn "The Python package has uncommitted changes; commit them so SOURCE.toml names the code that produced these values."
    println(isempty(changes) ? "No changes." : join(changes, "\n"))
    return nothing
end

main()
