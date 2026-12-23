# Numerical accuracy

This page compares the three built-in ⟨4,4,4⟩:48 schemes, [`dps48`](@ref)`(:rational)`
[Dumas2025](@cite), [`dps48`](@ref)`(:accurate)` [Dumas2026](@cite) and
[`dps48`](@ref)`(:accurate_261)` (PLinOpt, to appear in a new version of [Dumas2026](@cite)), with Strassen,
Strassen–Winograd and blocked classical multiplication. The numbers are measured, not taken
from the papers. There are two studies: the first (v0.1) applies the schemes with the reference
evaluator [`evaluate`](@ref) at `N = 256`; the second (v0.2, [below](@ref acc-fastmul))
uses [`fastmul!`](@ref), the recursive driver with BLAS leaves, with and without shared
additions, up to `N = 8192`. To reproduce them, run

```
julia --project=benchmark benchmark/accuracy.jl [extra_sms_prefix ...]      # v0.1 study
julia -t 4 --project=benchmark benchmark/accuracy_fastmul.jl               # fastmul! study (~45 min)
```

## Method

- `A` and `B` are `N × N` with `N = 256`, with entries drawn from three distributions:
  uniform on [0,1], uniform on [−1,1], and standard normal. Each cell uses 10 seeds and
  reports the median and the maximum over them.
- **Level ℓ** means the matrix is split `4^ℓ` ways in each dimension: ℓ recursion steps of a
  ⟨4,4,4⟩ scheme, or 2ℓ steps of a ⟨2,2,2⟩ scheme. So schemes are compared at the same
  block size. Blocks that remain (`256 / 4^ℓ`) are multiplied with BLAS. ℓ = 0 is plain
  BLAS `mul!`.
- Errors are in units of `eps(T)`, against a reference product computed in 256-bit
  `BigFloat`:
  - normwise: `e_F = ‖Ĉ − C‖_F / (‖A‖_F ‖B‖_F)`;
  - max-norm: `e_max = max|Ĉ − C| / (max|A| ⋅ max|B|)`.
- Schemes are applied with the reference evaluator [`evaluate`](@ref), which sums each linear
  combination naively in index order. The published straight-line programs for these
  schemes may order the additions differently, which can change the error. These results
  describe the bilinear schemes under naive evaluation.
- `accurate_261` is a later PLinOpt file (2026-12) with different coefficients, to appear in
  a new version of [Dumas2026](@cite). PLinOpt's `accurate_278` file is the same decomposition as `accurate`, up to the order and
  power-of-two scaling of the products. Its errors are identical, so it is not listed.

Environment: Julia 1.13.3, apple-m1, BLAS: libopenblas64_.0.3.30.dylib.

## Theoretical growth factors

For comparison with the measurements, here are the growth factor `γ∞,2` and the error-bound
exponent `log_k γ∞,2` of [Dumas2026](@cite), Eq. (4), as computed by [`growth_factor`](@ref)
and [`error_bound_exponent`](@ref) (lower is better). For Strassen, Strassen–Winograd and the
rational and accurate 48 schemes, the test suite checks all four `(p, q)` cases of the paper's
Table 2 against these functions.

| Scheme | γ∞,2 | log_k γ∞,2 |
| :--- | ---: | ---: |
| Strassen | 6.828 | 2.772 |
| Strassen–Winograd | 8 | 3 |
| DPS 48 rational | 38.162 | 2.627 |
| DPS 48 accurate | 25.456 | 2.335 |
| DPS 48 accurate\_261 | 22.627 | 2.25 |

## Results: Float64

Normwise error `e_F`, median / max over 10 seeds, in units of `eps(Float64)`:

| Scheme | ℓ | uniform [0,1] | uniform [−1,1] | normal |
| :--- | ---: | ---: | ---: | ---: |
| BLAS mul! | 0 | 1.4 / 1.41 | 0.151 / 0.153 | 0.152 / 0.152 |
| classical | 1 | 0.466 / 0.472 | 0.0797 / 0.0799 | 0.0793 / 0.08 |
| classical | 2 | 0.324 / 0.331 | 0.05 / 0.0501 | 0.0499 / 0.05 |
| classical | 3 | 0.314 / 0.321 | 0.0429 / 0.0431 | 0.0429 / 0.0431 |
| Strassen | 1 | 2.2 / 2.24 | 0.311 / 0.315 | 0.317 / 0.321 |
| Strassen | 2 | 3.92 / 4.07 | 0.719 / 0.728 | 0.731 / 0.738 |
| Strassen | 3 | 9.49 / 9.88 | 2.04 / 2.09 | 2.05 / 2.09 |
| Strassen–Winograd | 1 | 0.549 / 0.558 | 0.547 / 0.556 | 0.555 / 0.569 |
| Strassen–Winograd | 2 | 0.788 / 0.808 | 2.26 / 2.33 | 2.25 / 2.35 |
| Strassen–Winograd | 3 | 2.91 / 3.19 | 10.9 / 12.7 | 10.7 / 11.9 |
| DPS 48 rational | 1 | 2 / 2.02 | 0.349 / 0.351 | 0.354 / 0.358 |
| DPS 48 rational | 2 | 3.4 / 3.42 | 0.973 / 0.98 | 0.975 / 0.995 |
| DPS 48 rational | 3 | 7.76 / 7.95 | 3.31 / 3.35 | 3.29 / 3.4 |
| DPS 48 accurate | 1 | 1.35 / 1.36 | 0.248 / 0.249 | 0.253 / 0.254 |
| DPS 48 accurate | 2 | 1.65 / 1.68 | 0.501 / 0.507 | 0.507 / 0.514 |
| DPS 48 accurate | 3 | 2.57 / 2.62 | 1.23 / 1.24 | 1.24 / 1.26 |
| DPS 48 accurate\_261 | 1 | 1.25 / 1.26 | 0.247 / 0.249 | 0.25 / 0.252 |
| DPS 48 accurate\_261 | 2 | 1.44 / 1.45 | 0.494 / 0.499 | 0.497 / 0.502 |
| DPS 48 accurate\_261 | 3 | 2.24 / 2.31 | 1.2 / 1.22 | 1.21 / 1.22 |

Max-norm error `e_max`, median / max over 10 seeds, in units of `eps(Float64)`:

| Scheme | ℓ | uniform [0,1] | uniform [−1,1] | normal |
| :--- | ---: | ---: | ---: | ---: |
| BLAS mul! | 0 | 544 / 576 | 128 / 176 | 18.3 / 23.9 |
| classical | 1 | 192 / 192 | 40 / 48 | 6.79 / 7.97 |
| classical | 2 | 128 / 128 | 24 / 32 | 3.35 / 3.98 |
| classical | 3 | 64 / 128 | 17 / 24 | 3.33 / 3.98 |
| Strassen | 1 | 1.28e+03 / 1.54e+03 | 196 / 225 | 33.7 / 43.8 |
| Strassen | 2 | 3.39e+03 / 3.58e+03 | 526 / 562 | 82.4 / 103 |
| Strassen | 3 | 1.28e+04 / 1.36e+04 | 2.06e+03 / 2.42e+03 | 334 / 408 |
| Strassen–Winograd | 1 | 256 / 320 | 369 / 460 | 61.1 / 86.6 |
| Strassen–Winograd | 2 | 464 / 512 | 1.47e+03 / 2.13e+03 | 225 / 304 |
| Strassen–Winograd | 3 | 2.22e+03 / 2.5e+03 | 8.21e+03 / 1.14e+04 | 1.22e+03 / 1.58e+03 |
| DPS 48 rational | 1 | 1.02e+03 / 1.47e+03 | 163 / 176 | 25.7 / 33.9 |
| DPS 48 rational | 2 | 2.26e+03 / 2.82e+03 | 380 / 420 | 61.1 / 67.7 |
| DPS 48 rational | 3 | 6.37e+03 / 7.1e+03 | 1.27e+03 / 1.39e+03 | 198 / 261 |
| DPS 48 accurate | 1 | 1.18e+03 / 1.54e+03 | 130 / 162 | 20.9 / 25.9 |
| DPS 48 accurate | 2 | 3.26e+03 / 3.78e+03 | 228 / 284 | 34.7 / 45.5 |
| DPS 48 accurate | 3 | 7.49e+03 / 1.13e+04 | 566 / 640 | 82.9 / 114 |
| DPS 48 accurate\_261 | 1 | 640 / 704 | 112 / 124 | 17.7 / 23.2 |
| DPS 48 accurate\_261 | 2 | 960 / 1.09e+03 | 204 / 212 | 30.1 / 35.4 |
| DPS 48 accurate\_261 | 3 | 1.63e+03 / 2.11e+03 | 470 / 503 | 74 / 86.1 |

Float32 gives the same picture. In units of `eps(Float32)`, every normwise cell is within
15% of the Float64 value. The max-norm cells differ more where the errors are only a few
ulps, because there the Float64 values come out as round powers of two (64, 128). Run the
script for the full tables.

## Findings

1. **The accurate variant is clearly more accurate normwise.** At ℓ = 3 its normwise error
   is 2.6 to 3.0 times smaller than the rational scheme's, on all three distributions. It is
   also smaller than Strassen's at the same block size: 3.7 times smaller on [0,1], and
   about 1.7 times smaller on [−1,1] and normal.
2. **The rational scheme is not uniformly better than Strassen.** On [0,1] it beats Strassen
   at every level. On the zero-mean distributions it is worse at every level (3.3 against
   2.0 eps at ℓ = 3).
3. **In max-norm the picture depends on the data.** On zero-mean data the accurate variant
   gives 2.2 to 2.4 times smaller max-norm error than the rational scheme at ℓ = 3. On
   uniform [0,1] data it is slightly worse: median 7.5e3 against 6.4e3 eps, and max 1.1e4
   against 7.1e3. This is under naive evaluation; it does not test the paper's claim about
   its own straight-line program.
4. **The later `accurate_261` coefficients are the best 48 scheme in every column**, and
   much better in max-norm on [0,1] (1.6e3 against 7.5e3 eps at ℓ = 3).
5. **Strassen–Winograd** is the most accurate fast scheme on [0,1] up to ℓ = 2; at ℓ = 3
   both accurate 48 variants overtake it. On zero-mean data it is the least accurate at
   every level, reaching 11 eps normwise at ℓ = 3.
6. **Blocked classical multiplication** is more accurate than one BLAS call. Blocking acts
   like partial pairwise summation. It is the reference that every fast scheme loses to.

All errors stay small in absolute terms: at most 15 eps normwise for every scheme up to
ℓ = 3. How they grow with more levels and larger `N` is the subject of the next section.

## [Results with `fastmul!`](@id acc-fastmul)

The same measures with the recursive driver: block products with BLAS `mul!` (one thread),
programs compiled with [`SchemeProgram`](@ref), with and without sharing of common
subexpressions (`cse`). Sharing changes which additions are done and in what order, so it
can change the error. Raw output: `benchmark/results/accuracy-apple-m1.md`.

### Same setup as above (N = 256, Float64)

Normwise error `e_F`, median over 10 seeds, in units of `eps(Float64)`, without / with
sharing (the uniform [−1,1] column, which matches the normal one, is in the raw output):

| Scheme | ℓ | uniform [0,1] | normal |
| :--- | ---: | ---: | ---: |
| Strassen | 1 / 2 / 3 | 2.2 / 3.98 / 9.64 (no change) | 0.318 / 0.734 / 2.07 (no change) |
| Strassen–Winograd | 1 | 0.563 / 0.605 | 0.555 / 0.552 |
| Strassen–Winograd | 2 | 0.82 / 0.879 | 2.25 / 2.23 |
| Strassen–Winograd | 3 | 2.94 / 2.86 | 10.6 / 10.7 |
| DPS 48 rational | 1 | 2 / 1.95 | 0.354 / 0.328 |
| DPS 48 rational | 2 | 3.4 / 3.13 | 0.975 / 0.825 |
| DPS 48 rational | 3 | 7.76 / 6.85 | 3.29 / 2.56 |
| DPS 48 accurate | 1 | 1.35 / 1.23 | 0.253 / 0.235 |
| DPS 48 accurate | 2 | 1.65 / 1.28 | 0.509 / 0.423 |
| DPS 48 accurate | 3 | 2.57 / 1.85 | 1.24 / 0.942 |
| DPS 48 accurate\_261 | 1 | 1.25 / 1.15 | 0.25 / 0.233 |
| DPS 48 accurate\_261 | 2 | 1.44 / 1.12 | 0.497 / 0.414 |
| DPS 48 accurate\_261 | 3 | 2.24 / 1.58 | 1.21 / 0.917 |

Max-norm error `e_max` at ℓ = 3, median over 10 seeds, without / with sharing:

| Scheme | uniform [0,1] | uniform [−1,1] | normal |
| :--- | ---: | ---: | ---: |
| Strassen | 1.35e4 (no change) | 2.01e3 (no change) | 344 (no change) |
| Strassen–Winograd | 2.18e3 / 2.05e3 | 8.02e3 / 8.39e3 | 1.29e3 / 1.24e3 |
| DPS 48 rational | 6.37e3 / 5.62e3 | 1.27e3 / 994 | 198 / 152 |
| DPS 48 accurate | 7.76e3 / 4.83e3 | 575 / 438 | 87.6 / 71.8 |
| DPS 48 accurate\_261 | 1.63e3 / 1.02e3 | 470 / 350 | 74 / 53.7 |

- **Without sharing, `fastmul!` reproduces the evaluator's numbers**: exactly for the 48
  schemes, within 2% for Strassen and Strassen–Winograd. Blocked classical multiplication
  differs at ℓ = 2 and 3 (for example 0.72 against 0.31 eps on [0,1] at ℓ = 3), because the
  driver accumulates block products into `C` with `mul!(C, A, B, α, 1)` instead of summing
  fresh products; it is in the raw output.
- **Sharing makes the 48 schemes more accurate, at every level and in both norms.** With
  sharing they do 319–349 block additions per level instead of 752–960, so there are fewer
  roundings: at ℓ = 3 `accurate_261` drops from 2.24 to 1.58 eps normwise on [0,1] and
  from 1.63e3 to 1.02e3 eps in max-norm. Strassen has nothing to share; for
  Strassen–Winograd (24 → 15 additions) the effect is within ±10% either way.

### Error against N and against the cut-off

Larger problems mean more levels at a fixed cut-off. Float32 inputs, with a Float64 product
as the reference (the products of Float32 values are exact in Float64 and its summation
error is far below `eps(Float32)` for these sizes); the Float64 check below confirms the
picture. Normwise error, median over 3 seeds, units of `eps(Float32)`, cut-off 64, number
of levels in brackets:

| Scheme | data | N = 256 | 512 | 1024 | 2048 | 4096 | 8192 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| BLAS `mul!` | normal | 0.151 | 0.150 | 0.107 | 0.0782 | 0.0595 | 0.052 |
| classical ⟨2,2,2⟩ | normal | 0.0788 (2) | 0.0573 (3) | 0.0429 (4) | 0.0333 (5) | 0.0278 (6) | 0.0287 (7) |
| Strassen | normal | 0.316 (2) | 0.45 (3) | 0.639 (4) | 0.903 (5) | 1.31 (6) | 2.22 (7) |
| Strassen–Winograd | normal | 0.562 (2) | 1.03 (3) | 1.96 (4) | 3.63 (5) | 7.02 (6) | 15.6 (7) |
| DPS 48 rational | normal | 0.33 (1) | 0.313 (1) | 0.651 (2) | 0.62 (2) | 1.32 (3) | 1.5 (3) |
| DPS 48 accurate\_261 | normal | 0.235 (1) | 0.223 (1) | 0.333 (2) | 0.318 (2) | 0.485 (3) | 0.552 (3) |
| BLAS `mul!` | uniform [0,1] | 1.39 | 1.93 | 1.38 | 1.22 | 0.968 | 1.01 |
| classical ⟨2,2,2⟩ | uniform [0,1] | 0.438 (2) | 0.386 (3) | 0.409 (4) | 0.509 (5) | 0.697 (6) | 1.26 (7) |
| Strassen | uniform [0,1] | 2.18 (2) | 3.79 (3) | 6.5 (4) | 11.2 (5) | 19.7 (6) | 44.3 (7) |
| Strassen–Winograd | uniform [0,1] | 0.583 (2) | 0.639 (3) | 0.809 (4) | 1.17 (5) | 1.96 (6) | 4.49 (7) |
| DPS 48 rational | uniform [0,1] | 1.94 (1) | 2.59 (1) | 4.86 (2) | 6.52 (2) | 12.5 (3) | 21.8 (3) |
| DPS 48 accurate\_261 | uniform [0,1] | 1.14 (1) | 1.52 (1) | 1.7 (2) | 2.28 (2) | 2.61 (3) | 4.53 (3) |

Growth per level on normal data (from N = 512 to 8192), against the growth factor
[`growth_factor`](@ref) `γ∞,2`, which governs the worst-case bound:

| Scheme | measured growth per level | γ∞,2 | fitted α in error ∝ N^α | `error_bound_exponent` |
| :--- | ---: | ---: | ---: | ---: |
| Strassen–Winograd | 1.97 | 8 | 0.97 | 3 |
| Strassen | 1.49 | 6.83 | 0.56 | 2.77 |
| DPS 48 rational (per ⟨4,4,4⟩ level) | 2.19 | 38.2 | 0.55 | 2.63 |
| DPS 48 accurate\_261 (per ⟨4,4,4⟩ level) | 1.58 | 22.6 | 0.32 | 2.25 |

At N = 4096 (Float32, normal data), the error against the cut-off, which sets the number of
levels (in brackets):

| Scheme | 16 | 32 | 64 | 128 | 256 | 512 | 1024 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Strassen–Winograd | 27.9 (8) | 13.8 (7) | 6.99 (6) | 3.63 (5) | 1.92 (4) | 1.02 (3) | 0.386 (2) |
| Strassen | 3.03 (8) | 1.95 (7) | 1.31 (6) | 0.901 (5) | 0.629 (4) | 0.441 (3) | 0.221 (2) |
| DPS 48 rational | 3.29 (4) | 1.32 (3) | 1.32 (3) | 0.618 (2) | 0.618 (2) | 0.219 (1) | 0.219 (1) |
| DPS 48 accurate\_261 | 0.858 (4) | 0.486 (3) | 0.486 (3) | 0.318 (2) | 0.318 (2) | 0.157 (1) | 0.157 (1) |
| classical ⟨2,2,2⟩ | 0.0402 (8) | 0.031 (7) | 0.0278 (6) | 0.031 (5) | 0.0401 (4) | 0.0553 (3) | 0.0553 (2) |

**Float64 check.** The same table for Float64 up to N = 1024, against a 128-bit BigFloat
reference, agrees with the Float32 one to within 3% in units of `eps(T)` (raw output,
part D).

### Findings

1. **The error depends on the number of levels, not on N.** Strassen–Winograd with four
   levels gives 1.96 eps at N = 1024 (cut-off 64) and 1.92 eps at N = 4096 (cut-off 256).
   So the cut-off chosen for speed fixes the accuracy: the default cut-offs on the
   Performance page give 2–4 levels of Strassen–Winograd at N = 4096–8192, which keeps it
   at about 0.4–2 eps(T) normwise on zero-mean data.
2. **Each level multiplies the normwise error by a constant**, about 2 for
   Strassen–Winograd and 1.5 for Strassen on zero-mean data, about 1.6 per ⟨4,4,4⟩ level
   (two ⟨2,2,2⟩ levels' worth of size reduction) for `accurate_261`. These are far below the
   growth factors γ that drive the worst-case bounds (8, 6.8, 22.6), and the fitted
   exponents α are far below `error_bound_exponent`: the bounds are pessimistic for random
   data, and they do not rank the typical error: Strassen has the smaller growth factor
   (6.8 against 8) but ten times Strassen–Winograd's error on [0,1] data at N = 8192.
3. **For a given amount of saving, `accurate_261` is the most accurate scheme.** One
   ⟨4,4,4⟩ level keeps 48/64 of the multiplications, about as many as two Strassen levels
   (49/64). At the same cut-off (64) and N = 8192 its three levels give 0.55 eps on normal
   data, against 2.2 eps for Strassen's seven and 15.6 for Strassen–Winograd's, which keep
   a similar share of the multiplications ((48/64)³ ≈ 0.42 against (7/8)⁷ ≈ 0.39). On the Performance page it is also the scheme that ties
   Strassen–Winograd for speed at N = 8192.
4. **Strassen–Winograd is the least accurate fast scheme on zero-mean data and among the
   most accurate on [0,1] data**, as in the first study; Strassen is the reverse (44 eps
   on [0,1] at N = 8192).
5. **Sharing additions did not hurt in these measurements and helps the 48 schemes** (first
   table): use the default `cse = true`. Sharing changes the order of the sums, so this is
   a measured result for these schemes and inputs, not a guarantee.

## [Harder inputs: scaling, structure, cancellation](@id acc-inputs)

The studies above use well-scaled random data. Fast schemes add entries of different blocks
of `A` (and of `B`) before multiplying, so a large entry can swamp a small one in the same
sum; error bounds for fast schemes are normwise for this reason, while classical
multiplication also satisfies a componentwise bound [Ballard2016](@cite). This study
(`benchmark/accuracy_inputs.jl`, raw results in `benchmark/results/accuracy-inputs-apple-m1.csv`)
measures that on harder inputs.

Float32 inputs, Float64 reference, N = 512 and 2048, 5 seeds, `fastmul!` with cut-off 64 and
one BLAS thread (number of levels in brackets). Inputs, for `A` and `B` each:
*scaled 10^±k* is `D₁ X D₂` with `X` normal and log-uniform diagonal scalings in
10^±k on both sides (row and column scaling at once); *log-uniform* has entries of random
sign and magnitude 10^±3; *Hilbert*, *Cauchy* (`1/(xᵢ − yⱼ)`) and *Vandermonde* (`xᵢ^(j−1)`,
`xᵢ ∈ [0,1]`, so columns decay) are `A`, with a normal `B`; *cancelling* is
`[Y Y]·[X; E − X] = Y E` with `E` of size 10⁻³, so every entry of the product cancels.
Three measures: normwise `‖Ĉ − C‖_F / (‖A‖_F ‖B‖_F)`, componentwise
`maxᵢⱼ |Ĉ − C|ᵢⱼ / (|A| |B|)ᵢⱼ`, and relative `‖Ĉ − C‖_F / ‖C‖_F` (in the CSV). N = 2048,
with sharing:

Normwise error, median over 5 seeds, units of `eps(Float32)`:

| Input | BLAS `mul!` | classical ⟨2,2,2⟩ (5) | Strassen (5) | Strassen–Winograd (5) | 48 rational (2) | 48 accurate\_261 (2) | 48 accurate\_261 + SW (4) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| normal | 0.078 | 0.033 | 0.9 | 3.6 | 0.62 | 0.32 | 1.5 |
| uniform [0,1] | 1.2 | 0.51 | 11 | 1.2 | 6.5 | 2.3 | 1 |
| scaled 10^±2 | 0.08 | 0.031 | 0.89 | 3.7 | 0.62 | 0.32 | 1.5 |
| scaled 10^±4 | 0.062 | 0.028 | 0.86 | 3.8 | 0.59 | 0.31 | 1.5 |
| scaled 10^±6 | 0.039 | 0.021 | 0.74 | 3.7 | 0.57 | 0.31 | 1.4 |
| log-uniform 10^±3 | 0.069 | 0.031 | 0.9 | 3.6 | 0.62 | 0.32 | 1.5 |
| Hilbert × normal | 0.11 | 0.041 | 2.8 | 5.7 | 0.77 | 0.31 | 1.4 |
| Cauchy × normal | 0.078 | 0.032 | 1.1 | 3.9 | 0.63 | 0.35 | 1.4 |
| Vandermonde × normal | 0.083 | 0.034 | 1.1 | 7.7 | 0.64 | 0.44 | 2.2 |
| cancelling | 0.077 | 0.03 | 1.1 | 5.5 | 0.62 | 0.3 | 1.4 |

Componentwise error, median over 5 seeds, units of `eps(Float32)`:

| Input | BLAS `mul!` | classical ⟨2,2,2⟩ (5) | Strassen (5) | Strassen–Winograd (5) | 48 rational (2) | 48 accurate\_261 (2) | 48 accurate\_261 + SW (4) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| normal | 1.1 | 0.44 | 18 | 64 | 5.5 | 2.6 | 18 |
| uniform [0,1] | 8.9 | 3.5 | 234 | 14 | 98 | 30 | 10 |
| scaled 10^±2 | 6.2 | 2.1 | 4e8 | 1e9 | 1e8 | 7e7 | 4e8 |
| scaled 10^±4 | 7.5 | 3.7 | 5e16 | 2e17 | 2e16 | 1e16 | 5e16 |
| scaled 10^±6 | 8.1 | 4.5 | 4e24 | 1e25 | 2e24 | 1e24 | 5e24 |
| log-uniform 10^±3 | 4.3 | 1.7 | 103 | 374 | 33 | 16 | 98 |
| Hilbert × normal | 6.1 | 2.4 | 913 | 968 | 97 | 56 | 265 |
| Cauchy × normal | 2.3 | 1.1 | 117 | 663 | 38 | 23 | 183 |
| Vandermonde × normal | 8.5 | 7 | 2e5 | 2e6 | 2e5 | 8e4 | 4e5 |
| cancelling | 1.2 | 0.31 | 22 | 101 | 5.8 | 3 | 20 |

Findings:

1. **The normwise error hardly depends on the input.** Apart from uniform [0,1] data (see
   above), every scheme stays within a factor of about 3 of its value on normal data,
   whatever the scaling, structure or cancellation (the largest change: Strassen on
   Hilbert, 2.8 against 0.9), and the order of the schemes is the same as on normal data. The normwise results of the earlier
   sections carry over.
2. **Componentwise, fast schemes lose small entries of badly scaled products.** With row
   and column scalings in 10^±k, the componentwise error of every fast scheme grows like
   10^(4k): about 10⁸ eps at k = 2 and 10²⁴ at k = 6, so entries of the product that are
   small compared with others carry no correct digits, while BLAS and the blocked classical
   control stay at 2–8 eps. Columns that decay (Vandermonde) cost 10⁵–10⁶; Hilbert and
   Cauchy matrices about 20–1000. Turning sharing of additions on or off does not change
   this (finding 5): it comes from adding entries of different blocks, which every fast
   scheme does.
3. **`accurate_261` is the most accurate fast scheme on every input except uniform [0,1]**,
   in both measures, by a factor of 10 to 30 against Strassen–Winograd; on [0,1] data,
   Strassen–Winograd and 48 + SW are better, as in the first study.
4. **Cancellation is not the problem**: the cancelling product behaves like normal data in
   the normwise and componentwise measures. Relative to the (small) product, all methods
   lose accuracy (BLAS 5·10³ eps, fast schemes 2·10⁴ to 4·10⁵), the fast schemes 4 to 70
   times more than BLAS.
5. **Sharing additions changes the errors both ways**: by up to a factor of 2 better
   (componentwise, Vandermonde) and in 9 of 360 comparisons more than 10% worse, at most
   1.47 times (componentwise, badly scaled and Vandermonde inputs).

### [Nonnegative data other than uniform](@id acc-nonnegative)

`:auto` predicts errors with a model fitted on two kinds of data, normal and uniform [0,1].
This checks its `inputs = :nonnegative` setting on other nonnegative data: exponential,
lognormal (`exp(σx)`, `x` normal) and sparse (the given fraction of entries uniform on [0,1],
the rest zero), `A` and `B` alike. Float32, one BLAS thread, normwise error in units of
`eps(Float32)`, median over 5 seeds at N = 2048 and one seed at N = 6000, number of levels in
brackets (cut-off 64 and 512):

| Data | N | `mul!` | Strassen | Strassen–Winograd | accurate\_261 | accurate\_261 + SW |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| *predicted*, `:nonnegative` | 2048 | 0.46 | 12 (5) | 1.5 (5) | 1.9 (2) | 1.9 (4) |
| uniform [0,1] | 2048 | 1.2 | 11 | 1.2 | 2.3 | 1.0 |
| exponential | 2048 | 0.81 | 7.6 | 1.9 | 1.6 | 1.0 |
| lognormal, σ = 1 | 2048 | 0.56 | 6.2 | 2.4 | 1.3 | 1.1 |
| lognormal, σ = 2 | 2048 | 0.17 | 0.94 | 3.4 | 0.33 | 1.4 |
| sparse, 10% | 2048 | 0.03 | 1.3 | 3.2 | 0.34 | 1.3 |
| sparse, 1% | 2048 | 0.01 | 0.19 | 1.8 | 0.11 | 0.75 |
| *predicted*, `:nonnegative` | 6000 | 0.46 | 3.3 (3) | 0.94 (3) | 0.94 (1) | 1.2 (2) |
| uniform [0,1] | 6000 | 0.84 | 6.9 | 0.68 | 2.0 | 1.5 |
| exponential | 6000 | 0.56 | 4.6 | 0.58 | 1.3 | 1.0 |
| lognormal, σ = 1 | 6000 | 0.38 | 3.1 | 0.58 | 0.95 | 0.74 |
| lognormal, σ = 2 | 6000 | 0.13 | 0.33 | 0.63 | 0.13 | 0.28 |
| sparse, 10% | 6000 | 0.04 | 0.36 | 0.45 | 0.11 | 0.21 |

1. **On skewed or sparse data Strassen–Winograd loses its advantage.** Its error grows by a
   factor of 1.8 (lognormal, σ = 2) to 2.2 (10% sparse) per level from 3 to 5 levels, as on
   normal data, against 1.2 on uniform data. At five levels it is up to 2.2 times the
   `:nonnegative` prediction, and there `accurate_261` is about ten times more accurate.
   `inputs = :general`, the default, predicts more than the measured error for every scheme
   on the sparse and the σ = 2 data, and for Strassen–Winograd on all of these data.
2. **With few levels and large blocks the model is too low on uniform data**, for `:general`
   too: at most 3.1 times for fast schemes (`accurate_261`, one level, N = 2048, cut-off 256)
   and 4.2 times for `mul!` (N = 512); on exponential data 2.1 and 2.9 times. It was fitted at cut-off 64 and has no term for the
   block size.
3. So use `:nonnegative` only for entries of similar size, and treat `maxerror` as a limit on
   an estimate: leave a margin of 3 or more, or measure the error on your own data.

All cases, with N = 512 and 1024: `benchmark/results/accuracy-inputs-nonnegative-apple-m1.csv`
(script `benchmark/accuracy_inputs.jl --inputs=nonnegative`).

### [Diagonal scaling](@id acc-scaling)

`fastmul(A, B; scaling = :both)` (off by default) scales `A` and `B` by diagonal matrices of
powers of 2 before multiplying [Ballard2016](@cite); see [`fastmul!`](@ref). Componentwise
error at N = 512 (Float32, cut-off 64, median over 5 seeds, units of `eps(Float32)`;
`benchmark/accuracy_inputs.jl --sizes=512 --scaling=…`, results in
`benchmark/results/accuracy-inputs-scaling-*-apple-m1.csv`):

| Input | SW, none | SW, `:outside` | SW, `:inside` | SW, `:both` | accurate\_261, none | accurate\_261, `:both` | BLAS |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| normal | 15 | 22 | 15 | 22 | 1.9 | 3 | 2.5 |
| scaled 10^±2 | 3e8 | 200 | 1e8 | 110 | 4e7 | 22 | 9.6 |
| scaled 10^±4 | 1e16 | 520 | 4e15 | 290 | 2e15 | 67 | 8.6 |
| scaled 10^±6 | 5e23 | 900 | 2e23 | 510 | 2e23 | 68 | 6.8 |
| Hilbert × normal | 160 | 220 | 93 | 260 | 31 | 91 | 6.2 |
| Vandermonde × normal | 3e4 | 3e4 | 2e4 | 6e4 | 3e3 | 3e3 | 6.7 |
| cancelling | 22 | 44 | 22 | 44 | 2.4 | 4.5 | 1.5 |

Outside scaling removes almost all of the damage from row and column scaling (10²³ eps
becomes 10³); adding inside scaling gains a further factor of 2 to 3, and `accurate_261`
with `:both` comes within a factor of 10 of BLAS. Inside scaling alone hardly helps on these
inputs, but it is the one that matters when the columns of `A` and the rows of `B` have
opposite scales ([below](@ref acc-suggest-scaling)). On
inputs that are not badly scaled, scaling costs up to a factor of 3 (Hilbert, normal,
cancelling) and does not fix decaying columns (Vandermonde). The scaling itself is O(N²) work
and copies of `A` and `B`. So: use `scaling = :both` when rows or columns of the inputs differ
in scale by orders of magnitude and the small entries of the product matter; otherwise leave
it off, or use `mul!`.

### [Checking the inputs](@id acc-suggest-scaling)

[`suggest_scaling(A, B)`](@ref suggest_scaling) estimates in O(N²) operations how badly a fast
product would treat its small entries, for each `scaling` setting, and suggests one. A fast
scheme makes an error of about the same size, proportional to `‖A‖_F ‖B‖_F`, in every entry;
classical multiplication makes one proportional to `(|A||B|)ᵢⱼ`. The estimate is the ratio of
the two for the smallest entry found in the four rows and four columns of `|A||B|` with the
smallest sums. Compared with the measured componentwise error (Float32, N = 512, cut-off 64,
median over 3 seeds, units of `eps(Float32)`; `benchmark/scaling_check.jl`, which also has
N = 2048, results in `benchmark/results/scaling-check-*.txt`):

| Input | Suggested | Estimate, none | Estimate, suggested | SW, none | SW, suggested | accurate\_261, none | accurate\_261, suggested |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| normal | `:none` | 2 | 2 | 15 | 15 | 2 | 2 |
| rows of A, columns of B 10^±1 | `:outside` | 1.7e3 | 5.6 | 9.1e3 | 24 | 1.6e3 | 3.5 |
| rows of A, columns of B 10^±4 | `:outside` | 3.8e14 | 5.8 | 1.2e15 | 27 | 2.9e14 | 3.7 |
| columns of A × D, rows of B ÷ D, 10^±2 | `:inside` | 1e3 | 2.2 | 8.6e3 | 15 | 1.3e3 | 2.2 |
| rows of A and D as above, 10^±2 | `:both` | 2.2e6 | 10 | 1.3e7 | 35 | 2.5e6 | 4.9 |
| lognormal, σ = 2 | `:none` | 250 | 250 | 5.5e3 | 5.5e3 | 1.1e3 | 1.1e3 |
| Hilbert × normal | `:none` | 5.4 | 5.4 | 160 | 160 | 31 | 31 |
| Hilbert × Hilbert | `:none` | 14 | 14 | 5.4e3 | 5.4e3 | 1.5e3 | 1.5e3 |
| Vandermonde × normal | `:none` | 1.1e4 | 1.1e4 | 1.9e4 | 1.9e4 | 2.9e3 | 2.9e3 |

1. **Where rows, columns or the inner dimension were scaled by random factors in 10^±1 or
   wider, the suggestion was the best setting in every case**, for both schemes and sizes (with
   10^±0.5, within a factor of 5 of it). There the estimate follows the error of
   `accurate_261` to within a factor of about 3, over 14 orders of magnitude; for a single
   large row or entry it was up to 25 times too low. Strassen–Winograd's error is larger than
   that of `accurate_261`, 3 to 18 times at N = 512 and 5 to 32 times at N = 2048.
2. **The spreads alone would mislead.** The row maxima of a Hilbert matrix differ by a factor of
   512, and those of the lognormal matrices by about 100, but scaling makes both products
   worse, by up to 4 times (up to 9 at N = 2048).
3. **A large estimate that scaling does not lower** (Vandermonde, lognormal) means that small
   entries need `mul!`.
4. **It can miss damage** when a few entries dominate the norm. For Hilbert × Hilbert the
   estimate was 100 times too low, and `:outside` would have been better for
   Strassen–Winograd (150). For sparse matrices the smallest entry is often not in the rows and
   columns it looks at: in one test with 1% nonzero entries the estimate was 100 times or more
   too low.

On the M1 with one BLAS thread the check took 0.03 s at N = 2048 and 0.13 s at N = 4096
(Float32), against 0.18 s and 1.4 s for `mul!`.

