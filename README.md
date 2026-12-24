# BilinearSchemes.jl

[![CI](https://github.com/randsley/BilinearSchemes.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/randsley/BilinearSchemes.jl/actions/workflows/CI.yml?query=branch%3Amain)
[![Stable docs](https://img.shields.io/badge/docs-stable-blue.svg)](https://randsley.github.io/BilinearSchemes.jl/stable/)
[![Dev docs](https://img.shields.io/badge/docs-dev-blue.svg)](https://randsley.github.io/BilinearSchemes.jl/dev/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25576670.svg)](https://doi.org/10.5281/zenodo.25576670)

Recursive fast matrix multiplication from published bilinear (tensor-decomposition) schemes, such as Strassen, Strassen–Winograd and the rational ⟨4,4,4⟩:48 algorithms of Dumas, Pernet and Sedoglavic. Every scheme is verified exactly over the rationals before it is used, and runs on floating-point, GPU and exact element types.

```julia
using BilinearSchemes
A, B = rand(4096, 4096), rand(4096, 4096)

C = fastmul(A, B)                                  # Strassen–Winograd, BLAS below the cut-off
plan = plan_fastmul(dps48(:accurate_261), A, B)    # programs and workspace for this size
fastmul!(C, A, B, plan)                            # reuses the plan; no allocations for Float64
```

## Features

- `BilinearScheme` for any ⟨n,m,p⟩ decomposition, verified exactly; composition with `kron`; rank, recursive exponent, addition counts and error-growth factors.
- Built-in schemes: classical, Strassen, Strassen–Winograd, and three ⟨4,4,4⟩:48 schemes from PLinOpt.
- Readers for Perminov's JSON and the Lille/PLinOpt SMS formats, and on-demand, hash-checked downloads from Perminov's catalogue of 2319 schemes (`perminov_scheme(5, 5, 5)`).
- Recursive execution with shared common subexpressions, peeling of sizes that do not divide, and a cut-off to BLAS; plans with preallocated workspace.
- Automatic choice of scheme, levels and cut-off from a short measurement of your machine, with an optional error limit: `fastmul(A, B; scheme = :auto)` (CPU arrays).
- Optional diagonal scaling for badly scaled inputs: `scaling = :both`.
- A [Claude Code skill](skills/fast-matrix-multiplication) that helps to choose, measure and study schemes (from v0.4.2).
- Element types: Float32/64, Complex, BigFloat, GPU arrays (measured with CUDA.jl and Metal.jl), and matrices over rings from AbstractAlgebra.jl and Nemo.jl (finite fields, number fields, polynomial rings) through a package extension.

Whether it is faster than `mul!` depends on the size, element type, BLAS library and threads; the documentation reports measurements on an Apple M1, an AMD Ryzen/NVIDIA laptop and an NVIDIA T4, and the accuracy of every scheme, with their limits: for example, fast schemes keep a small normwise error but can lose the small entries of a product when the inputs are badly scaled. Start with [Which scheme should I use?](https://randsley.github.io/BilinearSchemes.jl/dev/choosing/)

## Installation

```julia
using Pkg
Pkg.add("BilinearSchemes")
```

Julia 1.10 or later.

## Credits

This package builds on Benson & Ballard's code generator (PPoPP 2015), the Lille catalogue and PLinOpt tools of Dumas, Pernet and Sedoglavic, Perminov's flip-graph catalogue, and Ian McInerney's earlier Julia package for fast matrix multiplication ([imciner2/FastMatrixMultiplication.jl](https://github.com/imciner2/FastMatrixMultiplication.jl)). See the documentation for references, and [CITATION.cff](CITATION.cff) to cite this package. The DOI [10.5281/zenodo.25576670](https://doi.org/10.5281/zenodo.25576670) stands for all versions and leads to the latest; each release also has its own on Zenodo.
