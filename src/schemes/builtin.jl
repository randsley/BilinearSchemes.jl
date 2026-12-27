# Built-in schemes: classical, Strassen, Strassen-Winograd, rational 4x4x4:48.

"""
    classical_scheme(n, m, p)

The classical ⟨n,m,p⟩ algorithm as a scheme of rank `nmp` (one product per `A[i,k] * B[k,j]`).
Applied recursively it is blocked classical multiplication, the baseline for accuracy.

```jldoctest
julia> classical_scheme(2, 2, 2)
BilinearScheme{Int64} "classical" ⟨2,2,2⟩ of rank 8
```
"""
function classical_scheme(n::Integer, m::Integer, p::Integer)
    r = n * m * p
    U, V, W = zeros(Int, n * m, r), zeros(Int, m * p, r), zeros(Int, n * p, r)
    s = 0
    for j in 1:p, k in 1:m, i in 1:n
        s += 1
        U[i+n*(k-1), s] = 1
        V[k+m*(j-1), s] = 1
        W[i+n*(j-1), s] = 1
    end
    return BilinearScheme("classical", (n, m, p), U, V, W)
end

# Build a ⟨2,2,2⟩ scheme from products written as block-index => coefficient pairs.
function _scheme222(name, prods, outs)
    r = length(prods)
    U, V, W = zeros(Int, 4, r), zeros(Int, 4, r), zeros(Int, 4, r)
    col(i, j) = i + 2 * (j - 1)
    for (s, (as, bs)) in enumerate(prods)
        for ((i, j), c) in as
            U[col(i, j), s] = c
        end
        for ((i, j), c) in bs
            V[col(i, j), s] = c
        end
    end
    for ((i, j), terms) in outs, (s, c) in terms
        W[col(i, j), s] = c
    end
    return BilinearScheme(name, (2, 2, 2), U, V, W)
end

"""
    strassen()

Strassen's ⟨2,2,2⟩ scheme of rank 7 [Strassen1969](@cite), with 18 additions.

```jldoctest
julia> strassen()
BilinearScheme{Int64} "Strassen" ⟨2,2,2⟩ of rank 7
```
"""
function strassen()
    prods = [
        ([(1, 1) => 1, (2, 2) => 1], [(1, 1) => 1, (2, 2) => 1]),  # M1
        ([(2, 1) => 1, (2, 2) => 1], [(1, 1) => 1]),                # M2
        ([(1, 1) => 1], [(1, 2) => 1, (2, 2) => -1]),               # M3
        ([(2, 2) => 1], [(2, 1) => 1, (1, 1) => -1]),               # M4
        ([(1, 1) => 1, (1, 2) => 1], [(2, 2) => 1]),                # M5
        ([(2, 1) => 1, (1, 1) => -1], [(1, 1) => 1, (1, 2) => 1]),  # M6
        ([(1, 2) => 1, (2, 2) => -1], [(2, 1) => 1, (2, 2) => 1]),  # M7
    ]
    outs = [
        (1, 1) => [1 => 1, 4 => 1, 5 => -1, 7 => 1],
        (1, 2) => [3 => 1, 5 => 1],
        (2, 1) => [2 => 1, 4 => 1],
        (2, 2) => [1 => 1, 2 => -1, 3 => 1, 6 => 1],
    ]
    return _scheme222("Strassen", prods, outs)
end

"""
    strassen_winograd()

The Winograd variant of Strassen's ⟨2,2,2⟩ scheme, of rank 7, which needs only 15
additions when common subexpressions are shared. Unlike Winograd's commutative
inner-product algorithm, this is a bilinear scheme, valid for non-commuting entries.

```jldoctest
julia> strassen_winograd()
BilinearScheme{Int64} "Strassen–Winograd" ⟨2,2,2⟩ of rank 7
```
"""
function strassen_winograd()
    # S1 = A21+A22, S2 = S1-A11, S3 = A11-A21, S4 = A12-S2
    # T1 = B12-B11, T2 = B22-T1, T3 = B22-B12, T4 = T2-B21
    prods = [
        ([(1, 1) => 1], [(1, 1) => 1]),                                               # P1 = A11 B11
        ([(1, 2) => 1], [(2, 1) => 1]),                                               # P2 = A12 B21
        ([(1, 2) => 1, (2, 1) => -1, (2, 2) => -1, (1, 1) => 1], [(2, 2) => 1]),      # P3 = S4 B22
        ([(2, 2) => 1], [(2, 2) => 1, (1, 2) => -1, (1, 1) => 1, (2, 1) => -1]),      # P4 = A22 T4
        ([(2, 1) => 1, (2, 2) => 1], [(1, 2) => 1, (1, 1) => -1]),                    # P5 = S1 T1
        ([(2, 1) => 1, (2, 2) => 1, (1, 1) => -1], [(2, 2) => 1, (1, 2) => -1, (1, 1) => 1]), # P6 = S2 T2
        ([(1, 1) => 1, (2, 1) => -1], [(2, 2) => 1, (1, 2) => -1]),                   # P7 = S3 T3
    ]
    outs = [
        (1, 1) => [1 => 1, 2 => 1],
        (1, 2) => [1 => 1, 6 => 1, 5 => 1, 3 => 1],
        (2, 1) => [1 => 1, 6 => 1, 7 => 1, 4 => -1],
        (2, 2) => [1 => 1, 6 => 1, 7 => 1, 5 => 1],
    ]
    return _scheme222("Strassen–Winograd", prods, outs)
end

const _PLINOPT_DATA = joinpath(@__DIR__, "data", "plinopt")
const _DPS48_FILES = Dict(:rational => "4x4x4_48_rational",
                          :accurate => "4x4x4_48_accurate",
                          :accurate_261 => "4x4x4_48_accurate_261")
const _DPS48_CACHE = Dict{Symbol,BilinearScheme{Rational{Int}}}()
const _DPS48_PROGRAMS = Dict{Symbol,ReducedScheme{Rational{Int}}}()
const _DPS48_LOCK = ReentrantLock()

"""
    dps48(variant = :rational; program = nothing)

The rational ⟨4,4,4⟩ scheme of rank 48 of Dumas, Pernet and Sedoglavic, valid over any ring
in which 2 is invertible (not in characteristic 2). All coefficients are dyadic, so they are
exact in binary floating point.

- `:rational`: the scheme of [Dumas2025](@cite) (PLinOpt file `4x4x4_48_rational`);
  error-bound exponent `log₄ γ∞,₂ ≈ 2.627`.
- `:accurate`: the more accurate variant of [Dumas2026](@cite) (version 3; PLinOpt file
  `4x4x4_48_accurate`); exponent `≈ 2.335`.
- `:accurate_261`: a later variant from PLinOpt [PLinOpt](@cite) (file
  `4x4x4_48_accurate_261`, PLinOpt pull request #42 by GitHub user 20000419, 2026-12), with
  `γ∞,₂ = 16√2` and exponent `2.25`, the most accurate of the three in this package's
  measurements. It is to appear in a new version of [Dumas2026](@cite).

The exponents are computed with the growth factor of [Dumas2026](@cite), Eq. (4).
The coefficients are read from the PLinOpt data files shipped with this package
[PLinOpt](@cite) and verified on first use.

With `program = :plinopt` the same scheme is returned as a [`ReducedScheme`](@ref) with the
sharing of additions of PLinOpt's straight-line programs (the `.slp` files of the same names):
289, 256 and 243 additions for the three variants, against 349, 330 and 319 with this
package's own sharing.

```jldoctest
julia> dps48()
BilinearScheme{Rational{Int64}} "DPS 4x4x4:48 rational" ⟨4,4,4⟩ of rank 48

julia> dps48(:accurate_261; program = :plinopt)
ReducedScheme{Rational{Int64}} "DPS 4x4x4:48 accurate_261" ⟨4,4,4⟩ of rank 48: 243 additions, from 4x4x4_48_accurate_261.slp
```
"""
dps48(variant::Symbol = :rational; program::Union{Nothing,Symbol} = nothing) = _dps48(variant, program)

function _dps48_file(variant)
    haskey(_DPS48_FILES, variant) ||
        throw(ArgumentError("unknown variant :$variant; use :rational, :accurate or :accurate_261"))
    return joinpath(_PLINOPT_DATA, _DPS48_FILES[variant])
end

function _dps48(variant, ::Nothing)
    file = _dps48_file(variant)
    return lock(_DPS48_LOCK) do
        get!(() -> read_sms(file, (4, 4, 4); name = "DPS 4x4x4:48 $variant"), _DPS48_CACHE, variant)
    end
end

function _dps48(variant, program::Symbol)
    program === :plinopt || throw(ArgumentError("unknown program :$program; use :plinopt or nothing"))
    file = _dps48_file(variant)
    return lock(_DPS48_LOCK) do
        get!(() -> read_slp(file, (4, 4, 4); name = "DPS 4x4x4:48 $variant"), _DPS48_PROGRAMS, variant)
    end
end
