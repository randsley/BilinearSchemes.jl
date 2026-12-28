# Which scheme should I use?

Short answer: **Strassen–Winograd** (the default of [`fastmul`](@ref)) for speed on large
matrices, **`dps48(:accurate_261)`** when the error matters more, and plain **`mul!`** for
small matrices or when every entry must be accurate. The numbers here are from an Apple M1
unless another machine is named; the pages linked have the full measurements.

## Let the package choose

```julia
C = fastmul(A, B; scheme = :auto)                  # fastest predicted plan, or mul!
plan = plan_fastmul(:auto, A, B; maxerror = 5)     # the same, with a limit on the error
fastmul_candidates(A, B)                           # every candidate and its predictions
```

`:auto` predicts the time, error and workspace of each candidate from a short measurement of
your machine and the accuracy study. With one BLAS thread its choice was within 2.6% (M1) and
5.6% (Ryzen) of the best plan measured at every size from 256 to 8192, and with several
threads within 2.1% (M1, four) and 8.6% (Ryzen, eight)
([Automatic selection](@ref perf-auto)). With several threads confirm a predicted gain with a
measurement. It works for matrices in ordinary memory, not for GPU arrays or AbstractAlgebra/Nemo matrices. `maxerror` limits the *predicted* error, an
estimate and not a bound: measured errors were up to 3 times larger for fast schemes
([Nonnegative data](@ref acc-nonnegative)).

## By element type and hardware

| Your matrices | Use | Why |
| :--- | :--- | :--- |
| Float32/64, small (below about N = 1000) | `mul!` | BLAS is faster |
| Float32/64, large, one BLAS thread | Strassen–Winograd | 0.69 (Float64) and 0.72 (Float32) of the time of OpenBLAS at N = 8192 |
| Float32/64, several BLAS threads | `:auto`, or measure | the cross-over moves up: N ≈ 3000–4000 with four threads, above 8192 with eight on the Ryzen |
| Float32, Apple Accelerate | `mul!` | no scheme was faster up to N = 8192 |
| BigFloat | Strassen–Winograd, `cutoff = 64` | level with `mul!` at N = 128, clearly faster at 256 ([BigFloat](@ref perf-bigfloat)) |
| Number fields, polynomial rings, generic GF(p) | Strassen–Winograd, `cutoff` 16–32 | 0.48–0.77 of the time of the ring's own product at the largest sizes tried (N = 128–512) ([Rings](@ref perf-rings)) |
| Nemo `ZZMatrix`, `fpMatrix` | Nemo's own `*` | FLINT already uses fast methods |
| Float64 on an NVIDIA GPU | Strassen–Winograd, pass `cutoff` | 0.71 at N = 8192 on an RTX 3080 Laptop ([CUDA](@ref perf-cuda)), 0.80 on a Tesla T4 ([T4](@ref perf-t4)) |
| Float32 on an NVIDIA GPU | `mul!` | no scheme was faster up to N = 16384 on the RTX 3080; a small gain (0.93) at N = 8192 on the T4 |
| Float16 on an NVIDIA GPU | `mul!` | no scheme was faster up to N = 16384 (RTX 3080) and 8192 (T4) |

## By accuracy

Every fast scheme has a larger error than `mul!`. Normwise error in units of `eps(Float32)`
at N = 8192 with cut-off 64, which is many more levels than the default cut-off gives
([Numerical accuracy](@ref acc-fastmul)):

| Scheme | normal entries | entries in [0,1] |
| :--- | ---: | ---: |
| `mul!` | 0.05 | 1.0 |
| `dps48(:accurate_261)` | 0.55 | 4.5 |
| Strassen | 2.2 | 44 |
| Strassen–Winograd | 16 | 4.5 |

- **Entries of both signs:** `dps48(:accurate_261)` is the most accurate fast scheme. With
  Strassen–Winograd below it, `[dps48(:accurate_261), strassen_winograd()]`, it is about as
  fast as Strassen–Winograd alone at N = 8192, with a smaller error.
- **Nonnegative entries of similar size:** Strassen–Winograd is as accurate as
  `accurate_261`, and simpler.
- **Skewed or sparse nonnegative entries:** as for entries of both signs, `accurate_261` is
  more accurate when there are several levels ([Nonnegative data](@ref acc-nonnegative)). With
  `:auto`, keep the default `inputs = :general`.
- **A little more speed from the 48 schemes:** pass `program = :plinopt`, for example
  `dps48(:accurate_261; program = :plinopt)`: 1.7 to 10.2% faster in the cases measured, with an error up
  to 5% larger ([Published sharing of additions](@ref perf-published)).
- **Rectangular matrices, or little memory:** a scheme of Perminov's catalogue whose format is
  shaped like the problem can be faster or need less workspace; measure it on your machine
  ([Schemes of the catalogue](catalogue.md)).
- **Fewer levels, smaller error:** raise `cutoff` or set `maxdepth`.

## When rows or columns differ in scale

If some rows or columns are many orders of magnitude larger than others and the small
entries of the product matter, do not use a fast scheme as it is: those entries can lose
every digit, even though the normwise error looks normal. Use `mul!`, or

```julia
C = fastmul(A, B; scheme = dps48(:accurate_261), scaling = :both)
```

which brings the worst error relative to `|A||B|` from about 10²³ to 70 eps in our test (Float32,
N = 512, scales up to 10^±6), against 7 for `mul!` ([Diagonal scaling](@ref acc-scaling)). Neither
`:auto` nor its error estimate detects badly scaled inputs; [`suggest_scaling`](@ref) does, and
tells you which setting helps:

```julia
s = suggest_scaling(A, B)      # s.scaling, s.estimates, s.spreads
C = fastmul(A, B; scheme = dps48(:accurate_261), scaling = s.scaling)
```

It is an estimate and can miss damage, in sparse matrices above all
([Checking the inputs](@ref acc-suggest-scaling)). If the estimate for the suggested setting is
still large (100 or more), use `mul!`.

## Rectangular problems

A scheme for ⟨n,m,p⟩ also multiplies in the five other orders of n, m and p, with the same
number of products: [`orient`](@ref) turns it to the shape of your problem and verifies the
result, [`orientations`](@ref) gives all six.

```julia
s = perminov_scheme(2, 2, 8)               # ⟨2,2,8⟩ of rank 28
plan = plan_fastmul(orient(s, (8, 2, 2)), A, B; cutoff = 1, maxdepth = 1)  # A tall
```

The orientations of a scheme differ in their additions, and `orient` takes the one with fewer
when two fit. For problems much wider or taller than square, a format shaped like the problem
was up to 9% faster than the built-in schemes on an AMD Ryzen with one BLAS thread, and gave
little elsewhere ([Schemes of the catalogue](catalogue.md)). `:auto` does not try other
orientations or catalogue schemes: time them next to `mul!` before relying on a gain.

## Memory

A plan needs workspace: `workspace_length(plan)` elements, also listed by
[`fastmul_candidates`](@ref). Limit it with the `memory` keyword of `:auto`, and build the
plan once if you multiply many matrices of the same size.
