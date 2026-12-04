using Documenter
using Alphalytics

DocMeta.setdocmeta!(Alphalytics, :DocTestSetup, :(using Alphalytics); recursive=true)

makedocs(;
    modules=[Alphalytics],
    sitename="Alphalytics.jl",
    format=Documenter.HTML(; prettyurls=get(ENV, "CI", "false") == "true"),
    pages=["Home" => "index.md", "Semantics" => "semantics.md"],
    checkdocs=:exports,
)

deploydocs(; repo="github.com/georgegee23/Alphalytics.jl.git", devbranch="master")
