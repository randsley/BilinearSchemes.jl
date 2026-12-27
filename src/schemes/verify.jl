# Exact verification of the Brent equations (sum_s U_is V_js W_ks = T_ijk).

"""
    VerificationResult

Returned by [`verify`](@ref). `failures` lists every elementary pair `(i, k, k′, j)`,
meaning `A = E_ik` and `B = E_k′j`, on which the scheme does not reproduce `A * B`.
"""
struct VerificationResult
    name::String
    format::NTuple{3,Int}
    rank::Int
    failures::Vector{NTuple{4,Int}}
end

Base.isempty(v::VerificationResult) = isempty(v.failures)

function Base.show(io::IO, v::VerificationResult)
    n, m, p = v.format
    print(io, "VerificationResult for \"", v.name, "\" ⟨", n, ",", m, ",", p, "⟩ of rank ",
          v.rank, ": ")
    if isempty(v.failures)
        print(io, "passed (exact, ", (n * m) * (m * p), " elementary pairs)")
    else
        print(io, "FAILED on ", length(v.failures), " of ", (n * m) * (m * p),
              " elementary pairs")
    end
end

"""
    verify(s::BilinearScheme) -> VerificationResult

Check `s` exactly, in integer arithmetic after clearing the denominators: evaluate it on every
pair of elementary matrices `A = E_ik`, `B = E_k′j` and compare with `A * B`. These `nm ⋅ mp` checks are
equivalent to the Brent equations, so they do not depend on any vectorisation convention
other than the one `BilinearScheme` documents.

```jldoctest
julia> verify(strassen())
VerificationResult for "Strassen" ⟨2,2,2⟩ of rank 7: passed (exact, 16 elementary pairs)
```
"""
function verify(s::BilinearScheme)
    n, m, p = s.format
    u, v, w, total, bound = _integer_factors(s)
    # `bound` limits every partial sum below, so Int cannot overflow when it fits.
    failures = bound <= typemax(Int) ? _brent_failures(Int, n, m, p, u, v, w, total) :
               _brent_failures(BigInt, n, m, p, u, v, w, total)
    return VerificationResult(s.name, s.format, rank(s), failures)
end

# Integer matrices u, v, w and an integer `total` such that, for all indices,
# Σ_q u[i,q] v[j,q] w[k,q] = total ⋅ Σ_q U[i,q] V[j,q] W[k,q]: the columns of the factors times
# their common denominators, and what is missing to one common denominator put into w. Also
# a bound on Σ_q |u[i,q] v[j,q] w[k,q]| and on every entry.
function _integer_factors(s::BilinearScheme)
    r = rank(s)
    scaled = map((s.U, s.V, s.W)) do X
        x = zeros(BigInt, size(X))
        dens = ones(BigInt, r)
        for q in 1:r
            col = [i => Rational{BigInt}(X[i, q]) for i in axes(X, 1) if !iszero(X[i, q])]
            dens[q] = mapreduce(c -> denominator(last(c)), lcm, col; init = big(1))
            for (i, c) in col
                x[i, q] = numerator(c) * div(dens[q], denominator(c))
            end
        end
        (x, dens)
    end
    (u, du), (v, dv), (w, dw) = scaled
    dens = du .* dv .* dw
    total = reduce(lcm, dens; init = big(1))
    bound = total
    for q in 1:r
        f = div(total, dens[q])
        isone(f) || (w[:, q] .*= f)
        largest = map(x -> max(big(1), maximum(abs, view(x, :, q); init = big(0))), (u, v, w))
        bound += prod(largest)
    end
    return u, v, w, total, bound
end

function _brent_failures(::Type{I}, n, m, p, u, v, w, total) where {I}
    r = size(u, 2)
    urows = [[q => I(u[i, q]) for q in 1:r if !iszero(u[i, q])] for i in axes(u, 1)]
    wcols = [[k => I(w[k, q]) for k in axes(w, 1) if !iszero(w[k, q])] for q in 1:r]
    vt = I.(permutedims(v))
    one_, c = I(total), zeros(I, n * p)
    failures = NTuple{4,Int}[]
    for j in 1:p, k′ in 1:m, k in 1:m, i in 1:n
        fill!(c, zero(I))
        for (q, a) in urows[i+n*(k-1)]            # A = E_ik, B = E_k′j
            b = vt[q, k′+m*(j-1)]
            iszero(b) && continue
            ab = a * b
            for (l, x) in wcols[q]
                c[l] += ab * x
            end
        end
        k == k′ && (c[i+n*(j-1)] -= one_)         # minus the entry of A * B
        all(iszero, c) || push!(failures, (i, k, k′, j))
    end
    return failures
end

"""
    isvalid_scheme(s::BilinearScheme) -> Bool

`true` when [`verify`](@ref) finds no failures.

```jldoctest
julia> isvalid_scheme(strassen_winograd())
true
```
"""
isvalid_scheme(s::BilinearScheme) = isempty(verify(s))
