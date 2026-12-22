# Diagonal scaling by powers of 2 before a fast multiplication (Ballard et al. 2016).

const _SCALINGS = (:none, :outside, :inside, :both)

# The power of 2 nearest to x (in the log sense); 1 for zero, Inf or NaN, so that empty
# rows, columns or ratios with a zero leave the matrix as it is. At most the largest finite
# power of 2: near floatmax the nearest one would be Inf.
_pow2(x::Real) = (iszero(x) || !isfinite(x)) ? one(x) :
    exp2(min(round(log2(x)), round(log2(floatmax(x) / 2))))

# Copies of A and B in element type T, scaled; r (M × 1) and c (1 × N) are the outside
# factors to apply to the product (nothing for :inside, which leaves the product unchanged).
function _scaled_inputs(A, B, ::Type{T}, scaling::Symbol) where {T}
    scaling in _SCALINGS ||
        throw(ArgumentError("scaling must be one of $(_SCALINGS), got :$scaling"))
    real(T) <: AbstractFloat ||
        throw(ArgumentError("scaling needs a floating-point element type, got $T"))
    As = similar(A, T); As .= A
    Bs = similar(B, T); Bs .= B
    r = c = nothing
    if scaling === :outside || scaling === :both
        r = _pow2.(maximum(abs, As; dims = 2))
        c = _pow2.(maximum(abs, Bs; dims = 1))
        As ./= r
        Bs ./= c
    end
    if scaling === :inside || scaling === :both
        s = _pow2.(sqrt.(vec(maximum(abs, As; dims = 1)) ./ vec(maximum(abs, Bs; dims = 2))))
        As ./= reshape(s, 1, :)
        Bs .*= s
    end
    return As, Bs, r, c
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

function _fastmul_scaled!(C, A, B, plan::FastMulPlan{T}, α, β, scaling) where {T}
    As, Bs, r, c = _scaled_inputs(A, B, T, scaling)
    r === nothing && return fastmul!(C, As, Bs, plan, α, β)
    μ, q = _splitpow2(convert(T, α))
    β = convert(T, β)
    if iszero(β)
        fastmul!(C, As, Bs, plan)
        C .= _mulpow2.(μ .* C, r, c, q)
    else
        P = fastmul!(similar(C), As, Bs, plan)
        C .= β .* C .+ _mulpow2.(μ .* P, r, c, q)
    end
    return C
end
