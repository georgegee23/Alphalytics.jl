# Reader for the golden data: inputs and Python results written by
# parity/parity.py (see README.md in this folder). Plain Julia, no packages
# beyond Dates, so the tests can load it before anything else.

module Golden

using Dates

const DIR = @__DIR__
const INPUTS = joinpath(DIR, "inputs")
const EXPECTED = joinpath(DIR, "expected")

_lines(path) = filter(!isempty, split(replace(read(path, String), "\r\n" => "\n"), '\n'))

"""
    read_input(name; strings = false) -> (; dates, names, values)

The input table `inputs/<name>.csv`: its dates, its column names and a matrix of
values, `missing` where the cell is empty. Values are `Float64`, or `String`
with `strings = true` (group labels).
"""
function read_input(name::AbstractString; strings::Bool=false)
    lines = _lines(joinpath(INPUTS, name * ".csv"))
    header = split(lines[1], ',')
    header[1] == "Date" ||
        error("$name.csv: expected a Date column first, got $(header[1])")
    names = String.(header[2:end])
    T = strings ? String : Float64
    dates = Vector{Date}(undef, length(lines) - 1)
    values = Matrix{Union{Missing,T}}(missing, length(lines) - 1, length(names))
    for (i, line) in enumerate(lines[2:end])
        cells = split(line, ','; keepempty=true)
        length(cells) == length(header) ||
            error("$name.csv, row $(i + 1): $(length(cells)) cells")
        dates[i] = Date(cells[1])
        for j in eachindex(names)
            c = cells[j + 1]
            isempty(c) || (values[i, j] = strings ? String(c) : parse(Float64, c))
        end
    end
    return (; dates, names, values)
end

"""
    read_groups_series() -> Dict{String, String}

The static group labels `inputs/groups_series.csv`, by asset.
"""
function read_groups_series()
    lines = _lines(joinpath(INPUTS, "groups_series.csv"))
    lines[1] == "asset,label" || error("groups_series.csv: unexpected header $(lines[1])")
    return Dict(String(a) => String(l) for (a, l) in (split(x, ',') for x in lines[2:end]))
end

"""Every input name, without the `.csv`."""
inputs() = sort!([splitext(f)[1] for f in readdir(INPUTS) if endswith(f, ".csv")])

"""Every case name, without the `.csv`."""
cases() = sort!([splitext(f)[1] for f in readdir(EXPECTED) if endswith(f, ".csv")])

"""
    read_expected(case) -> Vector{@NamedTuple{key::String, column::String, value::String}}

The Python result of `case` in long form: one row per value, keyed by the row
label (a date, an asset, a horizon, or empty for a scalar) and the column
name. Values are text: use [`value`](@ref) to parse one.
"""
function read_expected(case::AbstractString)
    lines = _lines(joinpath(EXPECTED, case * ".csv"))
    lines[1] == "key\tcolumn\tvalue" || error("$case.csv: unexpected header $(lines[1])")
    rows = @NamedTuple{key::String, column::String, value::String}[]
    for line in lines[2:end]
        parts = split(line, '\t'; keepempty=true)
        length(parts) == 3 || error("$case.csv: expected 3 fields in $(repr(line))")
        push!(rows, (key=String(parts[1]), column=String(parts[2]), value=String(parts[3])))
    end
    return rows
end

"""
    expected_error(case) -> Union{Nothing, String}

The name of the Python exception `case` raised (`"ValueError"`,
`"InsufficientHistoryError"`, ...), or `nothing` if it returned a result.
"""
function expected_error(case::AbstractString)
    rows = read_expected(case)
    return length(rows) == 1 && rows[1].column == "error" ? rows[1].value : nothing
end

"""
    value(text) -> Union{Float64, Date, String}

A golden value: a number (`"nan"` is `NaN`, which stands for Python's NaN,
i.e. missing or undefined), a date, or text.
"""
function value(text::AbstractString)
    x = tryparse(Float64, text)
    x === nothing || return x
    occursin(r"^\d{4}-\d{2}-\d{2}$", text) && return Date(text)
    return String(text)
end

end # module
