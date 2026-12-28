# News

## v0.5.0 (unreleased)

- `suggest_scaling(A, B)` checks in O(N²) operations whether a fast product would lose its
  small entries, and suggests a `scaling` setting (Accuracy page, "Checking the inputs").
- `save_record(file, plan; times, mul_times, error, …)` writes a plan, the versions, the machine
  and your measurements to a JSON file, without user name, host name or paths.
- `scheme_hash(scheme)` identifies a scheme by its exact coefficients.
- `read_slp` (PLinOpt's straight-line programs) and `read_perminov_reduced` (the catalogue's
  `_reduced.json` files) read schemes with the sharing of additions published by their authors.
  They return a `ReducedScheme`, which can be used wherever a scheme is multiplied with.
- `dps48(variant; program = :plinopt)` gives the ⟨4,4,4⟩:48 schemes with the additions shared as in
  PLinOpt's programs, shipped with the package: 17 to 24% fewer additions, and 1.6 to 10.2% faster (medians) on an Apple
  M1 and an AMD Ryzen (Performance page, "Published sharing of additions"). Not the default.
- `orientations(s)` and `orient(s, format)`: a scheme for ⟨n,m,p⟩ turned to the other five orders
  of n, m and p (rotations and transposition), each verified, for wide and tall problems. A
  `ReducedScheme` keeps its published sharing of additions.
- `verify` works in integer arithmetic on the nonzero coefficients: an ⟨8,8,8⟩ scheme of rank
  336 takes 0.01 s instead of 34 s. Plans for large schemes are also built faster. The programs
  are the same.
- New documentation page "Schemes of the catalogue": 1412 files of Perminov's catalogue scored, and
  the most promising plans timed on an Apple M1 and an AMD Ryzen. For square matrices they gain
  little over the schemes shipped with the package; for rectangular ones a format shaped like the
  problem was up to 9% faster than our plans on the Ryzen with one BLAS thread.

## v0.4.2

- A skill for Claude Code, `skills/fast-matrix-multiplication`, that helps to choose a scheme
  and to find, verify and describe schemes, with three scripts that also work on their own
  (documentation page "Claude skill").
- `scheme = :auto` validated with several BLAS threads, on an Apple M1 and an AMD Ryzen, and
  corrected: with several threads it now also times `mul!` at N = 2048 and 4096 (up to a few
  seconds, once per machine and configuration), and it takes `mul!` unless a fast scheme is
  predicted to gain at least 3%. Before, it could choose plans up to 1.7 times slower than
  `mul!` with 8 threads. The machine is measured again on first use.
- Error estimates of `:auto` checked on skewed and sparse nonnegative data (Accuracy page,
  "Nonnegative data other than uniform"). The documentation now says that
  `inputs = :nonnegative` is for entries of similar size, and that measured errors can be up to
  3 times the estimate (it said 2). The estimates themselves are unchanged.

### Fixed

- `scaling = :outside` and `:both` lost the smaller part of a complex `α` whose real and
  imaginary parts differ in size by more than the floating-point range allows, such as
  `1e-305 + 1e20im`.
- For matrices from AbstractAlgebra.jl and Nemo.jl, `scheme = :auto` is refused with an
  `ArgumentError` instead of a `MethodError`, and `fastmul!` with `α = 0` computes no products.
- With `FMM_PERMINOV_CACHE` set, the package's own scratch space is no longer created.

## v0.4.1

### Fixed

- `scaling = :outside` and `:both` could return `Inf`, `NaN` or zero for a representable
  product: the factors were multiplied back in an order that could overflow or underflow on
  the way, and the scale factor of a row or column with entries near `floatmax` was `Inf`.
  The default, `scaling = :none`, was not affected.
- Scaling could also lose a representable product because a scaled entry, or a product of two
  scaled entries, underflowed. When that can have changed the result, the product is now
  computed again with `mul!` on the unscaled inputs.
- `fastmul!` and `run_program!` with `α = 0` could return `NaN` when combinations of the inputs
  overflowed. As in `mul!`, `A` and `B` are now not read.
- A valid scheme with very large or very small coefficients could compile to a program with
  overflowing ones and return `Inf`. Coefficients are now combined exactly before conversion
  to the element type, and one that the element type cannot hold is an `ArgumentError`.
- `run_program!` returned an incomplete product when the sizes were not divisible by the
  format, and a wrong one when `C` shared memory with `A` or `B`. It now checks both, and the
  sizes and number of the slots.
- Matrix views that skip rows or reverse columns failed for BLAS element types.
- `plan_fastmul(scheme, A, B)` and `fastmul_candidates(A, B)` accepted matrices whose inner
  dimensions differ.

### Documentation

- `mul!` is the fallback of `scheme = :auto` and is marked feasible even if its predicted error
  is above `maxerror`.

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
