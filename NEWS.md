# News

## v0.4.1 (unreleased)

### Fixed

- `scaling = :outside` and `:both` could return `Inf`, `NaN` or zero for a representable
  product: the factors were multiplied back in an order that could overflow or underflow on
  the way, and the scale factor of a row or column with entries near `floatmax` was `Inf`.
  The default, `scaling = :none`, was not affected.

## v0.4.0

First registered version. The package was developed as FastMatrixMultiplication.jl and renamed
before registration, to leave that name to Ian McInerney's
[package](https://github.com/imciner2/FastMatrixMultiplication.jl). If you used it under the
old name, change it in `using` and install this package; nothing else changes.

### New

- **Automatic selection** (opt-in, CPU arrays only): `fastmul(A, B; scheme = :auto)` and
  `plan_fastmul(:auto, A, B)` choose the scheme, the number of levels and the cut-off, or
  plain `mul!`, from a short measurement of the machine, which is kept for later sessions.
  `maxerror` limits the predicted error and `memory` the workspace. `fastmul_candidates`
  lists every candidate with its predictions; `cost_model` and `CostModel` give access to
  the measurement. Validated with one BLAS thread on two machines, not yet with several.
- **Diagonal scaling** (off by default): `scaling = :outside`, `:inside` or `:both` in
  `fastmul` and `fastmul!` scales badly scaled floating-point inputs by powers of 2 before
  multiplying, so that small entries of the product keep far more of their accuracy.

### Documentation

- New page "Which scheme should I use?".
- Measurements of diagonal scaling, of `:auto` on an Apple M1 and an AMD Ryzen, and of CUDA
  on an NVIDIA Tesla T4.
- Corrections, among them: multiplying by the coefficient 3/4 can round (`addition_count`).

## v0.3.0 (not registered)

- `BilinearScheme` for any ⟨n,m,p⟩ decomposition, verified exactly over the rationals;
  composition with `kron`; rank, recursive exponent, addition counts and error-growth
  factors.
- Built-in schemes: classical, Strassen, Strassen–Winograd, and three ⟨4,4,4⟩:48 schemes
  from PLinOpt (`dps48`).
- Readers for PLinOpt/Lille SMS files (`read_sms`) and Perminov's JSON files
  (`read_perminov`); hash-checked downloads from Perminov's catalogue (`perminov_scheme`).
- `fastmul`, `fastmul!` and `plan_fastmul`: recursive multiplication with shared common
  subexpressions, peeling of sizes that do not divide, a cut-off to `mul!`, preallocated
  workspace and optional threaded block additions.
- GPU arrays (measured with CUDA.jl and Metal.jl), and matrices over rings from
  AbstractAlgebra.jl and Nemo.jl through a package extension.
- Studies of accuracy and performance in the documentation.
