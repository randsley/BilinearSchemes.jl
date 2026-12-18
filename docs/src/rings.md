# Matrices over rings (AbstractAlgebra and Nemo)

```@meta
DocTestSetup = :(using FastMatrixMultiplication)
```

`fastmul`, `fastmul!` and `plan_fastmul` also take matrices from
[AbstractAlgebra.jl](https://github.com/Nemocas/AbstractAlgebra.jl) and
[Nemo.jl](https://github.com/Nemocas/Nemo.jl) [Fieker2017](@cite): finite fields, number
fields, polynomial rings, residue rings, and Nemo's integer, rational and finite-field
matrices backed by FLINT [FLINT](@cite). The support is a package extension, loaded when
AbstractAlgebra is (Nemo loads it too), so the package itself does not depend on either.

```jldoctest rings
julia> using AbstractAlgebra

julia> F = GF(7);

julia> A = matrix(F, [i + 2j for i in 1:9, j in 1:9]); B = matrix(F, [i * j for i in 1:9, j in 1:9]);

julia> fastmul(A, B; cutoff = 2) == A * B       # Strassen–Winograd, peeling the odd row and column
true

julia> fastmul(A, B; scheme = dps48(), cutoff = 2) == A * B   # coefficient 1/2 is 4 in GF(7)
true
```

The result is exact: each block product is the ring's own matrix product, and the
scheme's additions are done in the ring.

## Coefficients

Scheme coefficients are converted into the ring once, when the plan is built. A
coefficient `n/d` needs `d` to be a unit of the ring. Schemes with integer coefficients
(Strassen, Strassen–Winograd, the classical schemes) work over every ring. The rational
⟨4,4,4⟩:48 schemes, with denominators 2, 4 and 8, are refused with an `ArgumentError` over the
integers, over ℤ[y], over ℤ/6ℤ and in characteristic 2, as they are for `Int` matrices:

```jldoctest rings
julia> fastmul(matrix(ZZ, [1 2; 3 4]), matrix(ZZ, [1 0; 0 1]); scheme = dps48(), cutoff = 1)
ERROR: ArgumentError: scheme "DPS 4x4x4:48 rational" has the coefficient 1//2, but 2 is not a unit in Integers
[...]
```

## Which rings can gain

- **Nemo's FLINT matrices** (`ZZMatrix`, `QQMatrix`, `fpMatrix`, `FqMatrix`): FLINT already
  multiplies them with fast methods of its own (multimodular and BLAS-based products, and
  Strassen-type recursion). In a first check on an Apple M1, FLINT's time grew by about 4–5×
  per doubling of N for integer and large-prime-field matrices, not the classical 8×. In the
  [study](@ref perf-rings), schemes on top of FLINT were level with FLINT at best (GF(p),
  N = 256) and otherwise 2–4.5 times slower. They work, but use FLINT's own `*`.
- **Generic matrices** (over number fields, polynomial rings, residue rings, and every ring
  without a FLINT matrix type): AbstractAlgebra multiplies these classically, and an element
  product is expensive compared with the loop around it. That is the case where a scheme
  pays, as for [BigFloat](@ref perf-bigfloat). On an Apple M1, Strassen–Winograd took 0.70–0.77
  of the time of `*` at N = 128 over number fields and ℤ[y], 0.48 over ℚ(∛2) at N = 256, and
  0.60 over AbstractAlgebra's GF(p) at N = 512 (see [Matrices over rings](@ref perf-rings)).

AbstractAlgebra has its own generic Strassen (`AbstractAlgebra.Strassen.mul!`, default
cut-off 1500, so pass a smaller `cutoff`). With the cut-off tuned it is as fast as `fastmul`
within a few per cent over number fields and polynomial rings (`fastmul` 0.48 against 0.56
over ℚ(∛2) at N = 256), and 5–10% faster over AbstractAlgebra's GF(p), whose elements are
cheap. The rational ⟨4,4,4⟩:48 schemes do not pay over these rings: over ℚ-based rings their
fractions make the elements grow, and over GF(p) they tie with Strassen–Winograd.

The default cut-off for these matrices is 32. Rings with expensive elements (number
fields, polynomials) did best at 16, by 2–6%.

## Notes

- `C` must not be `A` or `B`. Views of one matrix that overlap cannot be detected, so do
  not pass them.
- On generic matrices, `fastmul!` never shares element objects between blocks: AbstractAlgebra
  and Nemo update some elements (for example number-field elements) in place, and a shared
  element would change the caller's `A` or `B`.
