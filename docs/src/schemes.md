# Schemes

## Convention

A [`BilinearScheme`](@ref) for the format ⟨n,m,p⟩ (an `n × m` matrix `A` times an `m × p`
matrix `B`) with `r` multiplications is three factor matrices:

| Matrix | Size | Row index | Meaning |
| :--- | :--- | :--- | :--- |
| `U` | `nm × r` | `i + n(k-1)` | coefficient of `A[i,k]` in product `s` |
| `V` | `mp × r` | `k + m(j-1)` | coefficient of `B[k,j]` in product `s` |
| `W` | `np × r` | `i + n(j-1)` | coefficient of product `s` in `C[i,j]` |

Rows follow Julia's column-major `vec`. Product `s` is
`Mₛ = (Σ U[:,s] ⋅ vec(A)) × (Σ V[:,s] ⋅ vec(B))`, always with the combination of `A` on the
left, and `vec(C) = W ⋅ [M₁, …, Mᵣ]`.

## Verification

[`verify`](@ref) evaluates the scheme over `Rational{BigInt}` on every pair of elementary
matrices `A = E_ik`, `B = E_k′j` and checks the result equals `A ⋅ B` exactly. This is
equivalent to the Brent equations. Every scheme read from a file is verified before it is
returned, and the test suite verifies every built-in.

Because each product is (combination of `A`) × (combination of `B`), a scheme that passes is
also correct when the entries are matrix blocks that do not commute, so it can be applied
recursively. Commutative-only algorithms (Winograd's inner-product trick, Waksman's
algorithm) mix entries of `A` and `B` inside a product and cannot be written in this form.
The tests also evaluate every scheme on random integer matrix blocks, which checks that the
*code* never assumes commuting entries.

## Built-in schemes

| Function | Format | Rank | Coefficients | Source |
| :--- | :--- | ---: | :--- | :--- |
| [`classical_scheme`](@ref)`(n, m, p)` | ⟨n,m,p⟩ | nmp | 1 | |
| [`strassen`](@ref)`()` | ⟨2,2,2⟩ | 7 | ±1 | [Strassen1969](@cite) |
| [`strassen_winograd`](@ref)`()` | ⟨2,2,2⟩ | 7 | ±1 | Winograd variant |
| [`dps48`](@ref)`(:rational)` | ⟨4,4,4⟩ | 48 | ±1, ±1/2, ±1/4, ±1/8 | [Dumas2025](@cite) |
| [`dps48`](@ref)`(:accurate)` | ⟨4,4,4⟩ | 48 | ±1, ±2, ±1/2, ±1/4, ±3/4 | [Dumas2026](@cite) |
| [`dps48`](@ref)`(:accurate_261)` | ⟨4,4,4⟩ | 48 | ±1, ±1/2, ±1/4, ±3/4 | PLinOpt [PLinOpt](@cite), PR #42; forthcoming version of [Dumas2026](@cite) |

The three ⟨4,4,4⟩:48 schemes are read from PLinOpt data files [PLinOpt](@cite) shipped in
`src/schemes/data/plinopt/` under PLinOpt's CeCILL-B licence (see `SOURCES.md` there), with the agreement of
J.-G. Dumas. Their
coefficients are dyadic, so they are exact in binary floating point, but they need 2 to be
invertible: they cannot be used in characteristic 2.

## Reading schemes from files

[`read_sms`](@ref) reads the `L`, `R`, `P` SMS triple used by PLinOpt and the Lille catalogue
[SedoglavicFMM](@cite). In those files `L` and `R` have one row per product and `A`, `B`, `C`
are vectorised row-major; the reader transposes and permutes to the convention above, then
verifies.

[`read_perminov`](@ref) reads one scheme in the full JSON format of Perminov's flip-graph
catalogue [Perminov2026](@cite). There `u` and `v` have one row per product with `A` and `B`
vectorised row-major, and `w` has one row per product with `Cᵀ` vectorised row-major, which
is `C` in column-major order. Coefficients are integers or strings `"a/b"`. The reader
refuses schemes over GF(2) (`"z2": true`), which cannot be verified over the rationals, and
the `_reduced.json` files, which store shared subexpressions rather than `U`, `V`, `W`; those
have their own reader, below.

The readers verify every scheme they return, so a wrong reading of a convention fails
loudly instead of producing a scheme that computes the wrong product. The tests check this
by writing schemes in deliberately wrong conventions.

### Published sharing of the additions

By default this package looks for common subexpressions itself, with a greedy search. Some
authors publish a scheme together with a better sharing, found by a longer search. Two
readers keep it, each returning a [`ReducedScheme`](@ref) that can be used in place of a scheme
in [`fastmul`](@ref), [`plan_fastmul`](@ref) and [`SchemeProgram`](@ref):

- [`read_slp`](@ref) reads the straight-line programs (`_L.slp`, `_R.slp`, `_P.slp`) of PLinOpt
  [PLinOpt](@cite);
- [`read_perminov_reduced`](@ref) reads the `_reduced.json` files of Perminov's catalogue
  [Perminov2026](@cite).

PLinOpt's programs for the three ⟨4,4,4⟩:48 schemes are shipped with the package:

```julia
s = dps48(:accurate_261; program = :plinopt)
addition_count(s)                                  # of the published program
addition_count(SchemeProgram(s.scheme, Float64))   # of this package's own sharing
C = fastmul(A, B; scheme = s)
```

The factor matrices are obtained by expanding the shared form exactly, and then verified like
any other scheme. PLinOpt's programs were 1.6 to 10.2% faster (medians) than this package's own
sharing on the two machines measured ([Published sharing of additions](@ref perf-published)).
Other programs can keep more temporaries at once, which takes more workspace, and a different
order of the additions changes the rounding error, so measure both on your problem.

## Perminov's catalogue, downloaded on demand

The catalogue holds thousands of schemes, about 4 GB with its Maple and Matlab copies, so
the package does not ship them. It ships an index (format, rank, coefficient ring, size and
git hash) of the 2319 full-format JSON files under `schemes/results/` and `schemes/known/`
at one pinned commit of github.com/dronperminov/FastMatrixMultiplication ([`perminov_commit`](@ref)).
`schemes/known/` holds schemes found by others and gathered there (AlphaTensor among them);
each file names its source folder in its `path`.

```julia
julia> perminov_index(format = (4, 4, 4))          # what is available, nothing downloaded

julia> s = perminov_scheme(5, 5, 5)                 # smallest rank, any coefficients
julia> s = perminov_scheme(3, 3, 3; ring = :ZT)     # coefficients in {−1, 0, 1} only
```

[`perminov_scheme`](@ref) downloads one file (kilobytes to a few MB) from
raw.githubusercontent.com at the pinned commit, checks it against the git hash in the index,
keeps it in a Scratch.jl space of the package (removed by `Pkg.gc()` once the package is
uninstalled), then reads it with [`read_perminov`](@ref), which verifies it. Later calls
use the cached file, also offline. A file that does not match its hash is refused and not
cached. The catalogue is under the MIT licence; its schemes are credited to Perminov and
to the authors named in its README for the `known/` folders.

Files in the addition-reduced format (`_reduced.json`, and the folders that store `u_fresh`
and so on) and schemes over GF(2) are not in the index. `scripts/perminov_index.jl` regenerates
the index at a newer commit.

## Composing schemes

[`kron`](@ref Base.kron(::BilinearScheme, ::BilinearScheme))`(s1, s2)` is the tensor
product: a scheme for ⟨n₁n₂, m₁m₂, p₁p₂⟩ of rank `r₁r₂` that does the same multiplications
as applying `s1` to blocks and `s2` inside each block product. `s1` is the outer level, so
row `i₂ + n₂(i₁-1)` of the composed `A` is row `i₂` of block row `i₁`. For example,
`kron(strassen(), strassen())` is ⟨4,4,4⟩ of rank 49, one more multiplication than the
⟨4,4,4⟩:48 schemes. Growth factors multiply under `kron`, so composing never changes the
error-bound exponent.

## Metrics

| Function | Value |
| :--- | :--- |
| `rank(s)` | number of multiplications `r` |
| [`recursive_exponent`](@ref)`(s)` | `3 log r / log(nmp)`: the cost exponent when applied recursively |
| [`addition_count`](@ref)`(s)` | naive additions for `A`, `B` and `C`, and scalings by coefficients other than ±1 |
| [`growth_factor`](@ref)`(s; p, q)` | `γ_{p,q}` of [Dumas2026](@cite) |
| [`error_bound_exponent`](@ref)`(s; p, q)` | `log_k γ_{p,q}` for ⟨k,k,k⟩ |

The addition counts treat every linear combination separately. For the ⟨4,4,4⟩:48 schemes
they are far above what a straight-line program with shared subexpressions needs (760
naive additions for `dps48(:accurate)`, against 284 operations in the program of
[Dumas2026](@cite)), so they are an upper bound. [`SchemeProgram`](@ref) shares
common subexpressions and needs 319–349 block additions for these schemes.
