# The six orientations of a scheme. With D = Cᵀ, a scheme for ⟨n,m,p⟩ is a decomposition of
# trace(A B D), which is unchanged by cyclic shifts, so the same products give ⟨m,p,n⟩ and
# ⟨p,n,m⟩; and (AB)ᵀ = BᵀAᵀ gives the transposed formats.
using BilinearSchemes

"`X`, whose rows are the entries of an a × b matrix, with rows for those of its transpose."
_flip(X, a, b) = X[[i + a * (j - 1) for i in 1:a for j in 1:b], :]

"⟨n,m,p⟩ → ⟨m,p,n⟩."
function rotate(s::BilinearScheme)
    n, m, p = s.format
    return BilinearScheme(s.name * " rot", (m, p, n), s.V, _flip(s.W, n, p), _flip(s.U, n, m))
end

"⟨n,m,p⟩ → ⟨p,m,n⟩."
function transposed(s::BilinearScheme)
    n, m, p = s.format
    return BilinearScheme(s.name * " tr", (p, m, n), _flip(s.V, m, p), _flip(s.U, n, m),
                          _flip(s.W, n, p))
end

"Orientation `k` in 0:5: `k % 3` rotations, then a transposition if `k ≥ 3`. Verified."
function orient(s, k::Integer)
    t = s
    for _ in 1:k%3
        t = rotate(t)
    end
    k >= 3 && (t = transposed(t))
    isempty(verify(t)) || error("orientation $k does not verify")
    return t
end

"""
Format and additions `(A, B, C)` of orientation `k`, from those of the scheme. A linear map
with `a` inputs and `r` outputs computed with `x` additions gives its transpose with
`x + r − a` (transposition principle), which is what changing between input and output costs.
"""
function orient_counts(format, r, adds, k)
    (n, m, p), (a, b, c) = format, adds
    for _ in 1:k%3
        (n, m, p), (a, b, c) = (m, p, n), (b, c - (r - n * p), a + (r - n * m))
    end
    return k >= 3 ? ((p, m, n), (b, a, c)) : ((n, m, p), (a, b, c))
end

# Root-sum-square amplification of the errors of the products, over that of the classical
# algorithm (Sidebottom, arXiv:2611.38484, Eq. (4)), for the scheme as it is (output C) and
# for its two cyclic orientations ⟨m,p,n⟩ and ⟨p,n,m⟩, whose outputs are the transposes of the
# A and the B factor: trace(ABC) is symmetric, so U, V and W only change places. "streams"
# are the blocks read and written by the widest of the three passes (Section 4.2 there).
function amplifications(s)
    U, V, W = Float64.(s.U), Float64.(s.V), Float64.(s.W)
    n, m, p = s.format
    sq(X) = vec(sum(abs2, X; dims = 1))
    amp(out, x, y, inner) = sqrt(maximum(abs2.(out) * (sq(x) .* sq(y))) / inner)
    return amp(W, U, V, m), amp(U, V, W, p), amp(V, W, U, n)
end

# The program (temporaries and rows over `nin` inputs, as in `ReducedScheme`) of the
# transposed linear map: every use of a variable becomes a term of its definition, read
# backwards. Its inputs are the old rows and its rows the old inputs.
function _transpose_program(temps, rows, nin)
    T = eltype(rows)
    nout, uses = length(rows), [T() for _ in 1:nin+length(temps)]
    use!(v, w, c) = (i = findfirst(x -> x.first == w, uses[v]);
                     i === nothing ? push!(uses[v], w => c) : (uses[v][i] = w => uses[v][i].second + c))
    for (j, row) in enumerate(rows), (v, c) in row
        use!(v, j, c)
    end
    new = T[]
    for t in length(temps):-1:1
        terms = filter(x -> !iszero(x.second), uses[nin+t])
        isempty(terms) && continue
        w, f = length(terms) == 1 ? terms[1] : (push!(new, terms); (nout + length(new), one(big(1) // 1)))
        foreach(((v, c),) -> use!(v, w, f * c), temps[t])
    end
    return new, [filter(x -> !iszero(x.second), u) for u in uses[1:nin]]
end

_fliporder(a, b) = [i + a * (j - 1) for i in 1:a for j in 1:b]
# Renumber the inputs of a program that are the entries of an a × b matrix, for its transpose.
function _flipinputs(temps, rows, a, b)
    at = invperm(_fliporder(a, b))
    f(terms) = [(v <= a * b ? at[v] : v) => c for (v, c) in terms]
    return map(f, temps), map(f, rows)
end

function rotate(x::ReducedScheme{T}) where {T}
    n, m, p = x.scheme.format
    r = length(x.rows[1])
    At, Ar = _transpose_program(x.temps[1], x.rows[1], n * m)
    Ct, Cr = _transpose_program(x.temps[3], x.rows[3], r)
    Ct, Cr = _flipinputs(Ct, Cr, n, p)
    return ReducedScheme{T}(x.scheme.name * " rot", (m, p, n), x.source, (x.temps[2], Ct, At),
                            (x.rows[2], Cr, Ar[_fliporder(n, m)]))
end

function transposed(x::ReducedScheme{T}) where {T}
    n, m, p = x.scheme.format
    Bt, Br = _flipinputs(x.temps[2], x.rows[2], m, p)
    At, Ar = _flipinputs(x.temps[1], x.rows[1], n, m)
    return ReducedScheme{T}(x.scheme.name * " tr", (p, m, n), x.source, (Bt, At, x.temps[3]),
                            (Br, Ar, x.rows[3][_fliporder(n, p)]))
end
