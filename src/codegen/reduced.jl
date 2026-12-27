# Schemes with a published sharing of their additions: PLinOpt's straight-line programs
# (.slp) and Perminov's addition-reduced files (_reduced.json).

# A linear combination, in the order in which it is to be added up.
const _Exact = Rational{BigInt}
const _Terms = Vector{Pair{Int,_Exact}}

"""
    ReducedScheme{T}

A [`BilinearScheme`](@ref) together with a sharing of its additions chosen by its authors, as
read by [`read_slp`](@ref) and [`read_perminov_reduced`](@ref). It can be used wherever a scheme is
multiplied with: `fastmul(A, B; scheme = s)`, [`plan_fastmul`](@ref), also in a vector of
schemes for the recursion levels, and [`SchemeProgram`](@ref). The published temporaries then
take the place of this package's own sharing; with `cse = false` nothing is shared.

Fields: `scheme`, the scheme with the factor matrices obtained by expanding the shared form
exactly, so the two always agree; `source`, the name of the file; `temps[side]` and
`rows[side]`, for `A`, `B` and `C` in turn, the definitions of the temporaries and the linear
combinations that give the operands of the products (`A`, `B`) and the blocks of `C`. In
these a term `v => c` stands for `c` times input `v` (a block of `A` or `B` in column-major
order, or a product), or temporary `v - inputs` for larger `v`; temporaries refer to earlier
ones only.

[`rank`](@ref), [`verify`](@ref), [`scheme_hash`](@ref) and [`addition_count`](@ref) accept it;
the last counts the shared form.
"""
struct ReducedScheme{T}
    scheme::BilinearScheme{T}
    source::String
    temps::NTuple{3,Vector{_Terms}}
    rows::NTuple{3,Vector{_Terms}}
end

function ReducedScheme{T}(name::AbstractString, format::NTuple{3,Integer}, source::AbstractString,
                          temps::NTuple{3,Vector{_Terms}}, rows::NTuple{3,Vector{_Terms}}) where {T}
    n, m, p = Int.(format)
    r = length(rows[1])
    length(rows[2]) == r && length(rows[3]) == n * p || throw(DimensionMismatch(
        "$source: $(length.(rows)) linear forms do not fit format ⟨$n,$m,$p⟩"))
    for k in 1:3, terms in temps[k]
        isempty(terms) && throw(ArgumentError("$source: an empty temporary"))
    end
    U, V, Wt = (_expand(temps[k], rows[k], nin, source) for (k, nin) in enumerate((n * m, m * p, r)))
    s = BilinearScheme{T}(name, (n, m, p), T.(U), T.(V), T.(permutedims(Wt)))
    bad = verify(s)
    isempty(bad) || throw(ArgumentError("scheme read from $source does not verify: $bad"))
    return ReducedScheme{T}(s, source, temps, rows)
end

# The matrix (inputs × rows) of the linear forms `rows` with the temporaries replaced by
# their definitions.
function _expand(temps, rows, nin, source)
    E = zeros(_Exact, nin, length(temps))
    combine(terms, known) = begin
        x = zeros(_Exact, nin)
        for (v, c) in terms
            1 <= v <= nin + known ||
                throw(ArgumentError("$source: a linear form refers to an undefined variable"))
            v <= nin ? (x[v] += c) : (x .+= c .* view(E, :, v - nin))
        end
        x
    end
    for (t, terms) in enumerate(temps)
        E[:, t] = combine(terms, t - 1)
    end
    X = zeros(_Exact, nin, length(rows))
    for (q, terms) in enumerate(rows)
        X[:, q] = combine(terms, length(temps))
    end
    return X
end

LinearAlgebra.rank(s::ReducedScheme) = rank(s.scheme)
verify(s::ReducedScheme) = verify(s.scheme)

function addition_count(s::ReducedScheme)
    a, b, c = ntuple(k -> sum(t -> length(t) - 1, Iterators.flatten((s.temps[k], s.rows[k])); init = 0), 3)
    return (A = a, B = b, C = c, total = a + b + c)
end

function Base.show(io::IO, s::ReducedScheme{T}) where {T}
    n, m, p = s.scheme.format
    print(io, "ReducedScheme{", T, "} \"", s.scheme.name, "\" ⟨", n, ",", m, ",", p, "⟩ of rank ",
          rank(s), ": ", addition_count(s).total, " additions, from ", s.source)
end
