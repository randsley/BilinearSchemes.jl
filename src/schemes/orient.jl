# The six orientations of a scheme. With D = Cᵀ, a scheme for ⟨n,m,p⟩ is a decomposition of
# trace(A B D), which is unchanged by cyclic shifts, so the same products give ⟨m,p,n⟩ and
# ⟨p,n,m⟩; and (AB)ᵀ = BᵀAᵀ gives the transposed formats.

# Row order that turns the column-major entries of an a × b matrix into those of its transpose.
_fliporder(a, b) = [i + a * (j - 1) for i in 1:a for j in 1:b]
_flip(X, a, b) = X[_fliporder(a, b), :]

# ⟨n,m,p⟩ → ⟨m,p,n⟩: in trace(A B D) the factors move one place, so B's combinations become
# the new A's, D = Cᵀ's the new B's and A's the new outputs (entries reordered for transposes).
function _rotate(s::BilinearScheme{T}, name) where {T}
    n, m, p = s.format
    return BilinearScheme{T}(name, (m, p, n), s.V, _flip(s.W, n, p), _flip(s.U, n, m))
end

# ⟨n,m,p⟩ → ⟨p,m,n⟩, from (AB)ᵀ = BᵀAᵀ.
function _transposed(s::BilinearScheme{T}, name) where {T}
    n, m, p = s.format
    return BilinearScheme{T}(name, (p, m, n), _flip(s.V, m, p), _flip(s.U, n, m),
                             _flip(s.W, n, p))
end

# The program (temporaries and rows over `nin` inputs, as in `ReducedScheme`) of the
# transposed linear map: every use of a variable becomes a term of its definition, read
# backwards (transposition principle). Its inputs are the old rows and its rows the old inputs.
function _transpose_program(temps, rows, nin)
    nout, uses = length(rows), [_Terms() for _ in 1:nin+length(temps)]
    function use!(v, w, c)
        i = findfirst(x -> x.first == w, uses[v])
        i === nothing ? push!(uses[v], w => c) : (uses[v][i] = w => uses[v][i].second + c)
        return nothing
    end
    for (j, row) in enumerate(rows), (v, c) in row
        use!(v, j, c)
    end
    new = _Terms[]
    for t in length(temps):-1:1
        terms = filter(x -> !iszero(x.second), uses[nin+t])
        isempty(terms) && continue
        if length(terms) == 1
            w, f = terms[1]
        else
            push!(new, terms)
            w, f = nout + length(new), one(_Exact)
        end
        foreach(((v, c),) -> use!(v, w, f * c), temps[t])
    end
    return new, [filter(x -> !iszero(x.second), u) for u in uses[1:nin]]
end

# Renumber the inputs of a program that are the entries of an a × b matrix, for its transpose.
function _flipinputs(temps, rows, a, b)
    at = invperm(_fliporder(a, b))
    f(terms) = _Terms([(v <= a * b ? at[v] : v) => c for (v, c) in terms])
    return map(f, temps), map(f, rows)
end

function _rotate(x::ReducedScheme{T}, name) where {T}
    n, m, p = x.scheme.format
    r = length(x.rows[1])
    At, Ar = _transpose_program(x.temps[1], x.rows[1], n * m)
    Ct, Cr = _transpose_program(x.temps[3], x.rows[3], r)
    Ct, Cr = _flipinputs(Ct, Cr, n, p)
    return ReducedScheme{T}(name, (m, p, n), x.source, (x.temps[2], Ct, At),
                            (x.rows[2], Cr, Ar[_fliporder(n, m)]))
end

function _transposed(x::ReducedScheme{T}, name) where {T}
    n, m, p = x.scheme.format
    Bt, Br = _flipinputs(x.temps[2], x.rows[2], m, p)
    At, Ar = _flipinputs(x.temps[1], x.rows[1], n, m)
    return ReducedScheme{T}(name, (p, m, n), x.source, (Bt, At, x.temps[3]),
                            (Br, Ar, x.rows[3][_fliporder(n, p)]))
end

_name(s::BilinearScheme) = s.name
_name(x::ReducedScheme) = x.scheme.name
_format(s::BilinearScheme) = s.format
_format(x::ReducedScheme) = x.scheme.format

# Orientation `k` in 0:5: `k % 3` cyclic rotations, then a transposition if `k ≥ 3`; verified.
function _orientation(s::Union{BilinearScheme,ReducedScheme}, k::Integer)
    0 <= k <= 5 || throw(ArgumentError("orientation must be in 0:5, got $k"))
    k == 0 && return s
    f = _permuted(_format(s), k)
    name = string(_name(s), " (orientation ", k, ": ⟨", join(f, ','), "⟩)")
    t = s
    for _ in 1:k%3
        t = _rotate(t, name)
    end
    k >= 3 && (t = _transposed(t, name))
    # A ReducedScheme verifies when it is constructed; a plain scheme is checked here.
    t isa BilinearScheme && (bad = verify(t); isempty(bad) ||
        error("orientation $k of $(_name(s)) does not verify: $bad"))
    return t
end

"""
    orientations(s) -> Vector

The six orientations of the scheme `s` (a [`BilinearScheme`](@ref) or a
[`ReducedScheme`](@ref)), each verified exactly. A scheme for ⟨n,m,p⟩ also multiplies in the
formats ⟨m,p,n⟩ and ⟨p,n,m⟩ (cyclic rotations: with `D = Cᵀ` the scheme decomposes
`trace(A B D)`, which is unchanged by cyclic shifts) and ⟨p,m,n⟩, ⟨n,p,m⟩, ⟨m,n,p⟩ (their
transposes, from `(AB)ᵀ = BᵀAᵀ`), with the same number of products. Element `k + 1` is
orientation `k`: `k % 3` rotations, then a transposition if `k ≥ 3`; element 1 is `s` itself.
The others carry the orientation in their name.

The orientations differ in their additions and in their rounding errors, not in their rank.
For a [`ReducedScheme`](@ref) the published programs are carried over: a program turned from
input to output side by the transposition principle costs `x + q − a` additions if it had `x`
with `a` inputs and `q` outputs.

Use [`orient`](@ref) to get the one for a given format.

```jldoctest
julia> s = kron(strassen(), classical_scheme(1, 1, 2));  # ⟨2,2,4⟩ with 14 products

julia> [t.format for t in orientations(s)]
6-element Vector{Tuple{Int64, Int64, Int64}}:
 (2, 2, 4)
 (2, 4, 2)
 (4, 2, 2)
 (4, 2, 2)
 (2, 4, 2)
 (2, 2, 4)
```
"""
orientations(s::Union{BilinearScheme,ReducedScheme}) = [_orientation(s, k) for k in 0:5]

"""
    orient(s, format) -> scheme

The orientation of the scheme `s` (a [`BilinearScheme`](@ref) or a [`ReducedScheme`](@ref))
that multiplies in `format`, a tuple `(n, m, p)` for an `n × m` by `m × p` product of blocks;
see [`orientations`](@ref). `s` itself if it already has that format. Otherwise, if two
orientations have the format (a format with two equal sizes), the one with fewer additions
([`addition_count`](@ref)). An `ArgumentError` if `format` is not a permutation of the
format of `s`.

To multiply a wide or tall problem with a rectangular scheme, orient it to the shape of the
problem, for example `fastmul(A, B; scheme = orient(s, (4, 2, 2)))` when `A` has many more rows
than columns.

```jldoctest
julia> s = kron(strassen(), classical_scheme(1, 1, 2));

julia> t = orient(s, (4, 2, 2));

julia> t.format, size(t.U, 2), isvalid_scheme(t)
((4, 2, 2), 14, true)
```
"""
function orient(s::Union{BilinearScheme,ReducedScheme}, format::NTuple{3,Integer})
    f = Int.(format)
    f == _format(s) && return s
    ks = [k for k in 0:5 if _permuted(_format(s), k) == f]
    isempty(ks) && throw(ArgumentError(
        "$(_name(s)) has format ⟨$(join(_format(s), ','))⟩; no orientation of it has ⟨$(join(f, ','))⟩"))
    cands = [_orientation(s, k) for k in ks]
    return cands[argmin([addition_count(t).total for t in cands])]
end

function _permuted((n, m, p), k)
    f = ((n, m, p), (m, p, n), (p, n, m))[k%3+1]
    return k >= 3 ? (f[3], f[2], f[1]) : f
end
