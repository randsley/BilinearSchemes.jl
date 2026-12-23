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
