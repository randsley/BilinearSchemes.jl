# Diagonal scaling by powers of 2 before a fast multiplication (Ballard et al. 2016).

const _SCALINGS = (:none, :outside, :inside, :both)

# The power of 2 nearest to x (in the log sense); 1 for zero, Inf or NaN, so that empty
# rows, columns or ratios with a zero leave the matrix as it is.
_pow2(x::Real) = (iszero(x) || !isfinite(x)) ? one(x) : exp2(round(log2(x)))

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

function _fastmul_scaled!(C, A, B, plan::FastMulPlan{T}, α, β, scaling) where {T}
    As, Bs, r, c = _scaled_inputs(A, B, T, scaling)
    r === nothing && return fastmul!(C, As, Bs, plan, α, β)
    α, β = convert(T, α), convert(T, β)
    if iszero(β)
        fastmul!(C, As, Bs, plan)
        C .= α .* r .* C .* c
    else
        P = fastmul!(similar(C), As, Bs, plan)
        C .= β .* C .+ α .* r .* P .* c
    end
    return C
end
