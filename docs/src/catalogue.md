# Schemes of the catalogue

Perminov's catalogue [Perminov2026](@cite) has schemes in hundreds of formats. Are any of them
worth using in place of the ones this package ships? This page scores 1412 of its files and
times the most promising plans on two machines, against plans made of Strassen–Winograd and
`dps48(:accurate_261; program = :plinopt)`.

**Short answer** (Float64, OpenBLAS):

- **Square matrices, one BLAS thread:** little to gain. Apple M1: the best catalogue plans tied with
  ours (within 3%). AMD Ryzen: ⟨12,5,5⟩:204 was about 3% faster than ours at N = 8192, with a uniform
  error five times as large.
- **Rectangular matrices, one BLAS thread:** try a format shaped like the problem. On the Ryzen one
  level of ⟨5,7,3⟩:79 took 0.85 of the time of `mul!` for 8192 × 8192 × 1024, against 0.91 for
  the best of our plans. On the M1 the two were level.
- **Little memory:** some formats are as fast as one level of `dps48(:accurate_261)` with a third to
  a half of its workspace.
- **Several BLAS threads:** nothing in the catalogue clearly beat the plans the package already has,
  and `mul!` itself is often the best choice.

## Earlier work

[Sidebottom2026](@citet) asked a similar question on an Apple M4 Pro with Accelerate: a screen
of 65 published schemes and six Kronecker products, and of the catalogue by rank and blocks
moved, left the accurate ⟨2,2,2⟩:7, ⟨3,3,6⟩:40 and ⟨4,4,4⟩:48 schemes, and ruled out larger
formats. The study here is a check under other conditions: OpenBLAS, an x86-64 machine besides
an Apple one, workspace as a third measure, and block additions done one at a time, as this
package does them. That paper fuses the additions of a level into three passes over memory,
which changes what an addition costs, so the two studies can differ on the same scheme.

## What was scored

Every file of lowest rank in its format (809) and every file with a published sharing of
additions (603), at one pinned commit: 1412 files, 1182 different schemes, all verified
exactly. For each, `benchmark/results/catalogue-static.tsv` lists the rank and exponent, the
additions (without sharing, with this package's and with the published sharing), the growth
factor, the error amplification of [Sidebottom2026](@citet) and the workspace.

- The published sharing needs fewer additions than this package's own in 553 of the 603 files,
  as many in 50, and never more.
- At that commit the catalogue has no ⟨4,4,4⟩ scheme of rank below 49 and no ⟨3,3,6⟩ scheme of
  rank below 42. The accurate ⟨3,3,6⟩:40 of Dumas, Pernet and Sedoglavic, from PLinOpt [PLinOpt](@cite), was
  therefore added to the timings.

## How the plans were chosen and timed

Every scheme can be used in six orientations. For each problem a cost model predicted the time
of plans of up to three levels, mixing formats. Timed were our own plans, the predicted
trade-off between time and error amplification, the fastest predictions, and a few plans at random
among those predicted to be slow: 11 to 38 plans per problem. On the Ryzen the best plans of the M1
were added. Each plan was timed in alternation with one level of `dps48(:accurate_261)`, for three to
nine rounds.

These first runs used at most two levels of our own schemes, too few for one BLAS thread. The best
catalogue plans of both machines were therefore timed again, next to our plans with up to four
levels; the one-thread table below is from that second run.

Not every plan was timed, and the model ranks close plans poorly: measured speeds were between 30%
below and 24% above the prediction. Better plans than those below may exist. Treat differences under
3% as ties, and with several threads even larger ones.

Times are divided by that of `mul!`, as on the [Performance](performance.md) page. The error is
normwise, in units of `eps(Float32)`, for normal / uniform [0,1] entries, with the same levels
on a problem reduced to a longest side of 1024. The workspace is a multiple of the size of the
three matrices together. A plan `X / Y` has `X` on top and `Y` below it.

## One BLAS thread

Problems are rows of `A` × columns of `A` × columns of `B`; one number means square. "Ours" is
the fastest plan of the package's schemes, `W` is Strassen–Winograd and `D` is
`dps48(:accurate_261; program = :plinopt)`.

| Machine | Problem | Ours | Time | Error | Workspace | Catalogue | Time | Error | Workspace |
| :--- | :--- | :--- | ---: | ---: | ---: | :--- | ---: | ---: | ---: |
| M1 | 4608 | D / W | 0.77 | 0.41 / 1.2 | 1.30 | ⟨12,5,5⟩:204 / ⟨2,2,2⟩:7 | 0.77 | 0.93 / 5.3 | 1.00 |
| M1 | 8192 | D / W / W | 0.69 | 0.79 / 0.9 | 1.31 | ⟨16,9,16⟩:1380 | 0.71 | 0.62 / 3.5 | 0.91 |
| M1 | 8192 × 1024 × 8192 | W / W | 0.85 | 0.58 / 0.5 | 0.62 | ⟨4,4,10⟩:115 | 0.83 | 0.47 / 1.3 | 1.03 |
| M1 | 8192 × 8192 × 1024 | D / W | 0.84 | 0.41 / 1.2 | 1.33 | ⟨5,12,5⟩:204 | 0.83 | 0.33 / 1.3 | 0.58 |
| Ryzen | 4608 | W / W | 0.84 | 0.53 / 0.8 | 0.62 | ⟨6,9,6⟩:225 | 0.83 | 0.32 / 2.3 | 1.06 |
| Ryzen | 8192 | W / W / W / W | 0.74 | 1.87 / 0.8 | 0.66 | ⟨12,5,5⟩:204 | 0.72 | 0.48 / 4.2 | 0.98 |
| Ryzen | 8192 × 1024 × 8192 | W | 0.93 | 0.29 / 0.6 | 0.50 | ⟨6,2,10⟩:94 | 0.85 | 0.64 / 3.6 | 0.45 |
| Ryzen | 8192 × 8192 × 1024 | W / W | 0.91 | 0.50 / 0.8 | 0.62 | ⟨5,12,5⟩:204 | 0.85 | 0.32 / 1.3 | 0.58 |

At N = 2048 and 4096 on the M1, in the first runs, the best catalogue plans took 0.87 and 0.80;
Strassen–Winograd at its best depth takes 0.87 and 0.78 ([Performance](performance.md)).

- **Formats shaped like the problem paid on the Ryzen.** For 8192 × 8192 × 1024, ⟨5,7,3⟩:79 took
  0.85 with an error of 0.21 / 1.4 and a workspace of 0.39, and ⟨3,14,2⟩:70 took 0.88 with
  0.13 / 0.6 and 0.32, the smallest error of the fast plans in that table. More levels did not help our plans there, because
  the side of 1024 soon becomes too small. On the M1 these two took 0.85 and 0.88 as well, but
  there our best plan took 0.84.
- **Speed sometimes costs accuracy.** ⟨6,2,10⟩:94 was the fastest for 8192 × 1024 × 8192 on the
  Ryzen, with six times the uniform error of our best plan. ⟨16,2,3⟩:80 took 0.91 with twice.
- **Less workspace at the same speed.** On the M1 at N = 4608, one level of ⟨3,6,8⟩:108 took 0.81,
  the same as one level of `D`, with a workspace of 0.71 instead of 1.27. Its error was 0.27 / 2.1
  against 0.22 / 2.1.
- **Large formats are not ruled out here.** One level of ⟨16,9,16⟩:1380 came within 3% of our best
  plan at N = 8192 on both machines.
- **⟨3,3,6⟩:40 is good, but not better.** Above Strassen–Winograd at N = 4608 it took 0.77 on the
  M1, level with `D / W`, and 0.90 on the Ryzen, where `W / W` took 0.83 in the same run.

## Several BLAS threads

Time of the best plan of each kind, divided by that of `mul!`:

| Problem | M1, four threads: ours | Catalogue | Ryzen, eight threads: ours | Catalogue |
| :--- | ---: | ---: | ---: | ---: |
| 2048 | 1.02 | 1.10 | – | – |
| 4096 | 0.96 | 0.95 | – | – |
| 4608 | 0.94 | 0.94 | 0.99 | 0.97 |
| 8192 | 0.81 | 0.84 | 0.97 | 0.99 |
| 8192 × 1024 × 8192 | 1.02 | 1.00 | 1.18 | 1.14 |
| 8192 × 8192 × 1024 | 0.94 | 0.92 | 1.04 | 1.03 |

The products run on all threads but the block additions on one, so schemes with few additions
win and formats with many lose. Timings vary more too: `mul!` itself varied by up to 15%, and one plan
that seemed to take 0.80 took 1.00 when repeated. The catalogue's best at 4096 (M1) and 4608 (Ryzen) is
simply another ⟨2,2,2⟩:7 scheme.

## Using a scheme from the catalogue

[`perminov_scheme`](@ref) downloads and verifies a scheme by format and rank. The catalogue lists
each format once, with its sizes in increasing order. The other orders follow by rotation and
transposition; this is not yet part of the package's interface, but `benchmark/catalogue/orient.jl`
does it and verifies the result. To see whether a scheme helps for your problem, time it next to
`mul!` and your usual plan:

```julia
using BilinearSchemes, LinearAlgebra
include(joinpath(pkgdir(BilinearSchemes), "benchmark", "catalogue", "orient.jl"))
s = orient(perminov_scheme(3, 5, 7), 1)      # ⟨3,5,7⟩ rotated to ⟨5,7,3⟩
A, B = rand(8192, 8192), rand(8192, 1024)
C = zeros(8192, 1024)
plan = plan_fastmul(s, A, B; cutoff = 1, maxdepth = 1)
fastmul!(C, A, B, plan); mul!(C, A, B)       # compile first
@elapsed(fastmul!(C, A, B, plan)) / @elapsed(mul!(C, A, B))
```

`cutoff = 1, maxdepth = 1` asks for exactly one level. With the default cut-off the blocks can
count as too small, and the plan is then just `mul!`.

The timings above use the published sharing of additions where it is smaller
([`read_perminov_reduced`](@ref)).

## Reproducing

```bash
julia --project=. benchmark/catalogue/files.jl        # download all files, about 607 MB
julia --project=. benchmark/catalogue/static.jl       # static table (needs the files)
julia --project=. benchmark/catalogue/run.jl 1 times.txt    # timings, 1 BLAS thread (downloads what it times)
julia --project=. benchmark/catalogue/run.jl 1 recheck.txt --recheck   # the second run
julia benchmark/catalogue/summary.jl times.txt        # time, error and workspace trade-off
```

The timings are in `benchmark/results/catalogue-<cpu>-openblas-<threads>.txt` and
`catalogue-recheck-<cpu>-openblas-1.txt`, with Julia 1.13.5 on an Apple
M1 and an AMD Ryzen 9 5900HX (27 December 2026).
