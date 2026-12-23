# Diagonal scaling by powers of 2 before a fast multiplication (Ballard et al. 2016).

const _SCALINGS = (:none, :outside, :inside, :both)

# The power of 2 nearest to x (in the log sense); 1 for zero, Inf or NaN, so that empty
# rows, columns or ratios with a zero leave the matrix as it is. At most the largest finite
# power of 2: near floatmax the nearest one would be Inf.
_pow2(x::Real) = (iszero(x) || !isfinite(x)) ? one(x) :
    exp2(min(round(log2(x)), round(log2(floatmax(x) / 2))))

function _check_scaling(scaling::Symbol, ::Type{T}) where {T}
    scaling in _SCALINGS ||
        throw(ArgumentError("scaling must be one of $(_SCALINGS), got :$scaling"))
    scaling === :none || real(T) <: AbstractFloat ||
        throw(ArgumentError("scaling needs a floating-point element type, got $T"))
    return nothing
end

# Whether y, a power-of-2 multiple of x, is exact: scaling it back gives x. It is not when
# y underflowed.
_lossless(y, back, x) = isequal(y * back, x)

# Smallest nonzero |x| (of the real and imaginary parts); typemax for zero or NaN.
_absnz(x::Real) = (iszero(x) || isnan(x)) ? typemax(x) : abs(x)
_absnz(x::Complex) = min(_absnz(real(x)), _absnz(imag(x)))

# Copies of A and B in element type T, scaled; r (M × 1) and c (1 × N) are the outside
# factors to apply to the product (nothing for :inside, which leaves the product unchanged);
# and whether every scaled entry is exact.
function _scaled_inputs(A, B, ::Type{T}, scaling::Symbol) where {T}
    As = similar(A, T); As .= A
    Bs = similar(B, T); Bs .= B
    r = c = nothing
    exact = true
    if scaling === :outside || scaling === :both
        r = _pow2.(maximum(abs, As; dims = 2))
        c = _pow2.(maximum(abs, Bs; dims = 1))
        Ao, Bo = As, Bs
        As = Ao ./ r
        Bs = Bo ./ c
        exact = all(_lossless.(As, r, Ao)) && all(_lossless.(Bs, c, Bo))
    end
    if scaling === :inside || scaling === :both
        s = _pow2.(sqrt.(vec(maximum(abs, As; dims = 1)) ./ vec(maximum(abs, Bs; dims = 2))))
        Ao, Bo, sr = As, Bs, reshape(s, 1, :)
        As = Ao ./ sr
        Bs = Bo .* s
        exact = exact && all(_lossless.(As, sr, Ao)) && all(_lossless.(Bs, inv.(s), Bo))
    end
    return As, Bs, r, c, exact
end

# Whether a product of two scaled entries can underflow where the unscaled one (times α,
# q its power of 2) would not: only if some factor r[i] c[j] q is above 1.
function _products_underflow(As, Bs, r, c, q)
    R = typeof(q)
    _mulpow2(maximum(r; init = zero(R)), maximum(c; init = zero(R)), q) > 1 || return false
    a = mapreduce(_absnz, min, As; dims = 1, init = typemax(R))
    b = mapreduce(_absnz, min, Bs; dims = 2, init = typemax(R))
    return minimum(vec(a) .* vec(b); init = typemax(R)) < floatmin(R)
end

# Whether underflow can have changed an entry of P = As Bs by more than its rounding error.
# Each of the K terms of an entry is off by at most about eps * floatmin times
# 1 + max|As| + max|Bs| (its own underflow, and that of its two factors).
function _underflow_matters(P, As, Bs)
    R = real(eltype(P))
    amax, bmax = maximum(abs, As; init = zero(R)), maximum(abs, Bs; init = zero(R))
    tol = size(As, 2) * floatmin(R) * (1 + amax + bmax)
    small(x::Real) = abs(x) < tol
    small(x::Complex) = abs(real(x)) < tol || abs(imag(x)) < tol
    return any(small, P)
end

# p * x * y * z for powers of 2 x, y, z, multiplied in an order in which no intermediate
# result overflows or underflows unless the result does: factors on the same side of 1 one
# after the other, factors on opposite sides of 1 with each other first (which is exact).
_mulpow2(p, x, y) = (x >= 1) == (y >= 1) ? (p * x) * y : p * (x * y)
function _mulpow2(p, x, y, z)
    lo, hi = minmax(x, y)
    lo, mid = minmax(lo, z)
    mid, hi = minmax(mid, hi)
    return lo < 1 < hi ? _mulpow2(p, lo * hi, mid) : ((p * lo) * mid) * hi
end

# α = μ q with q a power of 2 and μ of size about 1 (q = 1 if α is zero, Inf or NaN).
function _splitpow2(α)
    q = _pow2(max(abs(real(α)), abs(imag(α))))
    return α / q, q
end

# Scaling moves the exponents of the inputs, so entries (or products of entries) far smaller
# than the largest of their row or column can underflow although the unscaled ones do not. If
# that can have changed an entry of the product, the product is computed again with `mul!` on
# the unscaled inputs. Decided from the product, not from the inputs alone: tiny entries are
# common (kernel matrices, for example) and nearly always harmless.
# The scaled product p times α, r, c. α is one or two pairs (μ, q) that add up to it.
_scaleback(p, r, c, (μ, q)::Tuple{Number,Real}) = _mulpow2(μ * p, r, c, q)
_scaleback(p, r, c, (s, t)::NTuple{2,Tuple}) = _scaleback(p, r, c, s) + _scaleback(p, r, c, t)

# α as pairs (μ, q) for `_scaleback`: one pair, unless α is complex and its smaller part
# underflows when divided by the power of 2 of the larger; then one for each part.
_splitparts(α::Real) = _splitpow2(α)
function _splitparts(α::Complex)
    μ, q = _splitpow2(α)
    isequal(μ * q, α) && return (μ, q)
    (a, p), (b, s) = _splitpow2(real(α)), _splitpow2(imag(α))
    return ((complex(a), p), (complex(zero(b), b), s))
end

function _fastmul_scaled!(C, A, B, plan::FastMulPlan{T}, α::T, β::T, scaling) where {T}
    As, Bs, r, c, exact = _scaled_inputs(A, B, T, scaling)
    r === nothing && exact && return fastmul!(C, As, Bs, plan, α, β)
    _, q = _splitpow2(α)
    risky = !exact || _products_underflow(As, Bs, r, c, q)
    P = fastmul!(iszero(β) ? C : similar(C), As, Bs, plan)
    risky && _underflow_matters(P, As, Bs) && return _leafmul!(C, A, B, α, β)
    r === nothing && return _accumulate!(C, P, α, β)
    return _addscaledback!(C, P, r, c, _splitparts(α), β)
end

# A function of its own: `parts` has one of two types for complex α.
function _addscaledback!(C, P, r, c, parts, β)
    if iszero(β)
        C .= _scaleback.(P, r, c, Ref(parts))
    else
        C .= β .* C .+ _scaleback.(P, r, c, Ref(parts))
    end
    return C
end

# The scaling is suggested only if it lowers the estimate at least this much: a smaller
# predicted gain can be a loss (docs: acc-suggest-scaling).
const _MIN_SCALING_GAIN = 3
const _SCALING_PROBES = 4      # rows of A and columns of B looked at

"""
    suggest_scaling(A, B)

Check whether a fast product of `A` and `B` would lose the small entries of the result, and
which `scaling` of [`fastmul!`](@ref) helps. Returns a named tuple:

- `scaling`: the suggested setting, `:none` unless another one lowers the estimate at
  least $(_MIN_SCALING_GAIN) times;
- `estimates`: for each setting (`none`, `outside`, `inside`, `both`), roughly how much larger
  the relative error of the worst entry is than for evenly sized entries (for which it is
  about 1 to 3): `‖A‖_F ‖B‖_F / √(MN)` over the smallest nonzero entry found in `|A||B|`,
  after scaling;
- `spreads`: the largest over the smallest nonzero value of the row maxima of `A` (`rows`), of
  the column maxima of `B` (`columns`), and of the ratios between the maxima of column `k` of
  `A` and row `k` of `B` (`inner`).

If the suggested setting still has a large estimate (100, say) and small entries matter, use
`mul!`: no scaling repairs, for example, columns of `A` that decay at different rates.

The estimate is a heuristic, not a bound. It looks at $(_SCALING_PROBES) rows and columns of the
product, so it costs O(N²) operations and temporary Float64 copies of `A` and `B`. It can be far too low
for sparse matrices and for matrices with a few dominant entries (see the Accuracy page).
Neither [`fastmul`](@ref) nor `scheme = :auto` calls it. The entries must be floating-point
and finite, and the matrices in ordinary memory (not on a GPU).

```jldoctest
julia> A = [1e6 2e6; 1.0 3.0]; B = [1.0 2.0; 3.0 1.0];

julia> s = suggest_scaling(A, B);

julia> s.scaling
:outside

julia> C = fastmul(A, B; cutoff = 1, scaling = s.scaling)
2×2 Matrix{Float64}:
  7.0e6  4.0e6
 10.0    5.0
```
"""
function suggest_scaling(A::AbstractMatrix, B::AbstractMatrix)
    size(A, 2) == size(B, 1) ||
        throw(DimensionMismatch("A has size $(size(A)), B has size $(size(B))"))
    _check_scaling(:both, promote_type(eltype(A), eltype(B)))
    all(isfinite, A) && all(isfinite, B) ||
        throw(ArgumentError("suggest_scaling needs finite entries"))
    a, b = promote(_unitabs(A), _unitabs(B))
    z = zero(eltype(a))
    ka, kb = maximum(a; dims = 1, init = z), maximum(b; dims = 2, init = z)
    spreads = (rows = _spread(maximum(a; dims = 2, init = z)),
               columns = _spread(maximum(b; dims = 1, init = z)),
               inner = _spread([y > 0 ? x / y : z for (x, y) in zip(vec(ka), vec(kb))]))
    if isempty(a) || isempty(b)
        return (scaling = :none, estimates = NamedTuple{_SCALINGS}((z, z, z, z)), spreads = spreads)
    end
    # Outside factors r, c as in `_scaled_inputs`; inside scaling leaves |A||B| as it is, so
    # its smallest entries are looked for once with and once without outside factors.
    one_r, one_c = ones(eltype(a), size(a, 1)), ones(eltype(b), size(b, 2))
    r, c = vec(_pow2.(maximum(a; dims = 2))), vec(_pow2.(maximum(b; dims = 1)))
    m, mo = _smallentry(a, b, one_r, one_c), _smallentry(a, b, r, c)
    no, ni = _scalednorms(a, b, one_r, one_c)
    oo, oi = _scalednorms(a, b, r, c)
    e = map((no, oo, ni, oi), (m, mo, m, mo)) do ref, small
        small == typemax(small) ? zero(small) : ref / small
    end
    best = minimum(e)
    i = e[1] < _MIN_SCALING_GAIN * best ? 1 : findfirst(<=(1.5 * best), e)::Int
    iszero(best) && (i = 1)
    return (scaling = _SCALINGS[i], estimates = NamedTuple{_SCALINGS}(e), spreads = spreads)
end

# |X| divided by its largest entry, in Float64 or wider: products of small entries of Float32
# matrices would underflow in Float32.
function _unitabs(X)
    R = promote_type(Float64, real(eltype(X)))
    Y = Matrix{R}(undef, size(X))
    Y .= abs.(X)
    m = maximum(Y; init = zero(R))
    iszero(m) || (Y ./= m)
    return Y
end

function _spread(v)
    lo, hi = typemax(eltype(v)), zero(eltype(v))
    for x in v
        x > 0 && ((lo, hi) = (min(lo, x), max(hi, x)))
    end
    return hi > 0 ? hi / lo : one(hi)
end

# Smallest nonzero entry of a*b, entry (i, j) divided by r[i] c[j], in the rows and columns
# with the smallest sums; typemax if a*b is zero.
function _smallentry(a, b, r, c)
    rowsum = (a * (b * inv.(c))) ./ r
    colsum = (b' * (a' * inv.(r))) ./ c
    function probes(v)
        idx = findall(>(0), v)
        return partialsort!(idx, 1:min(_SCALING_PROBES, length(idx)); by = i -> v[i])
    end
    p, q = probes(rowsum), probes(colsum)
    small(X) = minimum(x -> x > 0 ? x : typemax(x), X; init = typemax(eltype(X)))
    return min(small((a[p, :] * b) ./ r[p] ./ c'), small((a * b[:, q]) ./ r ./ c[q]'))
end

# ‖a‖ ‖b‖ / √(MN), about the size of the error of a fast scheme in every entry, for a with
# its rows divided by r and b with its columns divided by c: without and with inside scaling.
function _scalednorms(a, b, r, c)
    R = eltype(a)
    K = size(a, 2)
    as, am = zeros(R, K), zeros(R, K)          # per inner index: sum of squares, maximum
    bs, bm = zeros(R, K), zeros(R, K)
    for k in 1:K
        s = m = zero(R)
        @inbounds @simd for i in eachindex(r)
            x = a[i, k] / r[i]
            s += x * x
            m = max(m, x)
        end
        as[k], am[k] = s, m
    end
    for j in eachindex(c)
        cj = c[j]
        @inbounds @simd for k in 1:K
            x = b[k, j] / cj
            bs[k] += x * x
            bm[k] = max(bm[k], x)
        end
    end
    s = _pow2.(sqrt.(am ./ bm))
    f = 1 / sqrt(R(length(r) * length(c)))
    return sqrt(sum(as)) * sqrt(sum(bs)) * f,
           sqrt(sum(as ./ s .^ 2)) * sqrt(sum(bs .* s .^ 2)) * f
end
