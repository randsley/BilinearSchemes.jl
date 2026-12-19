using FastMatrixMultiplication
using Documenter
using DocumenterCitations

bib = CitationBibliography(joinpath(@__DIR__, "src", "refs.bib"); style = :authoryear)

DocMeta.setdocmeta!(FastMatrixMultiplication, :DocTestSetup, :(using FastMatrixMultiplication); recursive=true)

makedocs(;
    modules=[FastMatrixMultiplication],
    authors="Nigel Randsley",
    sitename="FastMatrixMultiplication.jl",
    plugins=[bib],
    format=Documenter.HTML(;
        canonical="https://randsley.github.io/FastMatrixMultiplication.jl",
        edit_link="main",
    ),
    pages=[
        "Home" => "index.md",
        "Which scheme should I use?" => "choosing.md",
        "Schemes" => "schemes.md",
        "Numerical accuracy" => "accuracy.md",
        "Performance" => "performance.md",
        "Rings (AbstractAlgebra, Nemo)" => "rings.md",
        "Claude skill" => "skill.md",
        "API" => "api.md",
        "References" => "references.md",
    ],
)

deploydocs(;
    repo="github.com/randsley/FastMatrixMultiplication.jl",
    devbranch="main",
)
