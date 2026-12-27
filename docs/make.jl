using BilinearSchemes
using Documenter
using DocumenterCitations

bib = CitationBibliography(joinpath(@__DIR__, "src", "refs.bib"); style = :authoryear)

DocMeta.setdocmeta!(BilinearSchemes, :DocTestSetup, :(using BilinearSchemes); recursive=true)

makedocs(;
    modules=[BilinearSchemes],
    authors="Nigel Randsley",
    sitename="BilinearSchemes.jl",
    plugins=[bib],
    format=Documenter.HTML(;
        canonical="https://randsley.github.io/BilinearSchemes.jl",
        edit_link="main",
    ),
    pages=[
        "Home" => "index.md",
        "Which scheme should I use?" => "choosing.md",
        "Schemes" => "schemes.md",
        "Numerical accuracy" => "accuracy.md",
        "Performance" => "performance.md",
        "Schemes of the catalogue" => "catalogue.md",
        "Rings (AbstractAlgebra, Nemo)" => "rings.md",
        "Claude skill" => "skill.md",
        "API" => "api.md",
        "References" => "references.md",
    ],
)

deploydocs(;
    repo="github.com/randsley/BilinearSchemes.jl",
    devbranch="main",
)
