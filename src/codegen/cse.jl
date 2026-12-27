# Common subexpression elimination for the linear maps of a scheme: greedy pair-sharing, as
# in Benson & Ballard's generator [Benson2015] and PLinOpt's tools.
#
# A linear map is a list of rows, each a sparse combination of variables `1:nvars` stored as
# `var => coef` pairs sorted by variable. The most frequent pair `(cᵢ xᵢ, cⱼ xⱼ)`, up to a
# common factor, is replaced by a new variable `t = aᵢ xᵢ + aⱼ xⱼ` (so `cᵢ xᵢ + cⱼ xⱼ = λ t`)
# in every row that holds it, and the search repeats until no pair occurs twice. Each
# replacement in `k` rows saves `k − 1` additions.

# Sparse rows of a scheme's factor matrices.
_sparse_column(X::AbstractMatrix{S}, q) where {S} =
    Pair{Int,S}[i => X[i, q] for i in axes(X, 1) if !iszero(X[i, q])]
_sparse_row(X::AbstractMatrix{S}, i) where {S} =
    Pair{Int,S}[q => X[i, q] for q in axes(X, 2) if !iszero(X[i, q])]

_exactdiv(a::Integer, b::Integer) = div(a, b)
_exactdiv(a, b) = a / b

# Normalised form of the pair `cᵢ xᵢ + cⱼ xⱼ` (i < j): `λ (aᵢ xᵢ + aⱼ xⱼ)` with
# `λ = sign(cᵢ) gcd(cᵢ, cⱼ)`, so `aᵢ > 0` and `aᵢ, aⱼ` are coprime integers. Integer schemes
# keep integer coefficients, and two pairs that differ by a factor share one key.
function _pairkey(x::Pair{Int,S}, y::Pair{Int,S}) where {S}
    (i, ci), (j, cj) = x, y
    λ = sign(ci) * gcd(ci, cj)
    return (i, j, _exactdiv(ci, λ), _exactdiv(cj, λ)), λ
end

"""
    _cse(rows, nvars) -> (temps, rows)

Greedy pair-sharing on `rows` (vectors of `var => coef` sorted by variable, over variables
`1:nvars`). Returns the new temporaries, `temps[t]` defining variable `nvars + t` as a
two-term combination of earlier variables, and the rewritten rows. Ties are broken by the
lowest pair `(i, j, aᵢ, aⱼ)`, so the result is deterministic.
"""
function _cse(rows::Vector{Vector{Pair{Int,S}}}, nvars::Int) where {S}
    rows = [copy(row) for row in rows]
    temps = Vector{Pair{Int,S}}[]
    # Occurrences of every pair, updated as rows change. `heap` orders the pairs by count,
    # then by key; an entry whose count is out of date is skipped when it comes up.
    K = Tuple{Int,Int,S,S}
    counts = Dict{K,Int}()
    heap = Tuple{Int,K}[]
    where_ = [Int[] for _ in 1:nvars]             # rows that hold, or held, a variable
    for (q, row) in enumerate(rows)
        for x in eachindex(row)
            push!(where_[first(row[x])], q)
            for y in x+1:lastindex(row)
                key, _ = _pairkey(row[x], row[y])
                counts[key] = get(counts, key, 0) + 1
            end
        end
    end
    for (key, c) in counts
        c > 1 && push!(heap, (-c, key))
    end
    sort!(heap)                                   # a sorted vector is a heap
    touched = Set{K}()
    function count!(x, y, d)
        key, _ = _pairkey(x, y)
        c = get(counts, key, 0) + d
        iszero(c) ? delete!(counts, key) : (counts[key] = c)
        push!(touched, key)
        return nothing
    end
    while !isempty(heap)
        c, best = _heappop!(heap)
        get(counts, best, 0) == -c || continue
        i, j, ai, aj = best
        push!(temps, Pair{Int,S}[i => ai, j => aj])
        t = nvars + length(temps)
        push!(where_, Int[])
        empty!(touched)
        for q in where_[i]
            row = rows[q]
            x = findfirst(p -> first(p) == i, row)
            y = findfirst(p -> first(p) == j, row)
            (x === nothing || y === nothing) && continue
            px, py = row[x], row[y]
            key, λ = _pairkey(px, py)
            key == best || continue
            deleteat!(row, (x, y))
            count!(px, py, -1)
            new = t => λ                # t is the largest variable so far: row stays sorted
            for other in row
                first(other) < i ? count!(other, px, -1) : count!(px, other, -1)
                first(other) < j ? count!(other, py, -1) : count!(py, other, -1)
                count!(other, new, 1)
            end
            push!(row, new)
            push!(where_[t], q)
        end
        for key in touched
            n = get(counts, key, 0)
            n > 1 && _heappush!(heap, (-n, key))
        end
    end
    return temps, rows
end

# Rational coefficients: the same computation in Int, on the rows times the common
# denominator `d` of all coefficients. Pairs have the same keys, since these are coprime
# integers whatever the scale; only the factors λ, and so the coefficients left in the rows,
# are `d` times larger. They never grow (λ is a gcd), so nothing overflows.
function _cse(rows::Vector{Vector{Pair{Int,S}}}, nvars::Int) where {S<:Rational}
    d = big(1)
    for row in rows, (_, c) in row
        d = lcm(d, big(denominator(c)))
    end
    scaled = [Pair{Int,Int}[] for _ in rows]
    for (new, row) in zip(scaled, rows), (v, c) in row
        x = big(numerator(c)) * div(d, denominator(c))
        abs(x) <= typemax(Int) ||
            return invoke(_cse, Tuple{Vector{Vector{Pair{Int,Q}}} where {Q},Int}, rows, nvars)
        push!(new, v => Int(x))
    end
    temps, shared = _cse(scaled, nvars)
    return [Pair{Int,S}[v => S(c) for (v, c) in t] for t in temps],
           [Pair{Int,S}[v => S(c // d) for (v, c) in row] for row in shared]
end

# Binary min-heap on a vector.
function _heappush!(h::Vector, x)
    push!(h, x)
    k = length(h)
    while k > 1 && h[k] < h[k>>1]
        h[k], h[k>>1] = h[k>>1], h[k]
        k >>= 1
    end
    return h
end

function _heappop!(h::Vector)
    top, x = h[1], pop!(h)
    isempty(h) && return top
    k, n = 1, length(h)
    while 2k <= n
        c = 2k < n && h[2k+1] < h[2k] ? 2k + 1 : 2k
        h[c] < x || break
        h[k] = h[c]
        k = c
    end
    h[k] = x
    return top
end
