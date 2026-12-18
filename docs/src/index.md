# FastMatrixMultiplication.jl

Recursive fast matrix multiplication from published bilinear (tensor-decomposition) schemes, such as Strassen and the rational 4x4x4:48 algorithm. Each scheme is verified exactly over the rationals before code generation, and runs on floating-point and exact element types.

## Usage

```julia
using FastMatrixMultiplication
A, B = rand(4096, 4096), rand(4096, 4096)

C = fastmul(A, B)                                  # Strassen–Winograd, BLAS below the cut-off
plan = plan_fastmul(dps48(:accurate_261), A, B)    # programs and workspace for this size
fastmul!(C, A, B, plan)                            # reuses the plan; no allocations for Float64
```

A plan applies the scheme recursively while the blocks stay at or above the cut-off, and peels off the rows and columns that do not divide. Whether `fastmul` is faster than `mul!` depends on the size, the element type, the BLAS library and its threads: the [Performance](performance.md) page has the measurements on an Apple M1, where Strassen–Winograd is 0.69–0.85 of the time of `mul!` at N = 8192, depending on the BLAS, and slower than `mul!` for small matrices and for Float32 with Apple Accelerate, and on an AMD Ryzen laptop with an NVIDIA GPU.

Not sure which scheme, or whether to use one at all? See [Which scheme should I use?](choosing.md)

Matrices over finite fields, number fields, polynomial rings and other rings from AbstractAlgebra.jl and Nemo.jl work too, through a package extension: see [Matrices over rings](rings.md).

## Prior work

This package builds on earlier work, which it credits:

- Benson and Ballard's code generator for practical fast matrix multiplication [Benson2015](@citet).
- The Lille catalogue of fast matrix multiplication algorithms [SedoglavicFMM](@cite) and the PLinOpt straight-line program tools [PLinOpt](@cite).
- Perminov's flip-graph catalogue of schemes in small formats [Perminov2026](@cite).
- Ian McInerney's Julia prototype of the same name [McInerney2023](@cite).
