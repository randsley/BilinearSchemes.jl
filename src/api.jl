# Public API: fastmul, fastmul!.

function _check_sizes(C, A, B)
    _check_inner(A, B)
    size(C) == (size(A, 1), size(B, 2)) ||
        throw(DimensionMismatch("C is $(size(C)), but A B is $((size(A, 1), size(B, 2)))"))
    (Base.mightalias(C, A) || Base.mightalias(C, B)) &&
        throw(ArgumentError("C must not share memory with A or B"))
    return nothing
end

"""
    fastmul!(C, A, B, plan::FastMulPlan, α = true, β = false; scaling = :none)
    fastmul!(C, A, B, α = true, β = false; scheme = strassen_winograd(), scaling = :none, cutoff, maxdepth, cse = true)

`C = β C + α A B` by recursive fast matrix multiplication, with `mul!` semantics (`β = 0`
never reads `C`, `α = 0` never reads `A` or `B`; `C` must not share memory with `A` or `B`). The first form uses a plan from
[`plan_fastmul`](@ref) for `C`'s element type and these sizes; for BLAS element types on the
CPU with `threads = 1` it allocates nothing (threaded additions spawn tasks, element types
such as `BigFloat` allocate in their own arithmetic, and GPU back ends may allocate in their
libraries). A plan holds the workspace, so one plan must not be used by two calls running
at the same time (for example from different tasks); give each task its own plan. The
second builds the plan first; the other keywords are those of [`plan_fastmul`](@ref).

`scaling` (off by default) scales `A` and `B` by diagonal matrices of powers of 2 before
multiplying, to reduce the error of fast schemes on badly scaled inputs
[Ballard2016](@cite): `:outside` gives each row of `A` and each column of `B`
largest entry about 1 and scales the product back; `:inside` balances column `k` of `A`
against row `k` of `B` (the product is unchanged); `:both` does `:outside`, then `:inside`.
Fast schemes add entries of different blocks, so without scaling the small entries of a
badly scaled product can lose all their digits (see the accuracy page);
[`suggest_scaling`](@ref) checks for this and suggests a setting. Scaling by powers
of 2 is exact unless an entry, or a product of two entries, underflows. If that can have
changed an entry of the product by more than rounding does, the product is computed again
with `mul!` on the unscaled inputs. Scaling needs a
floating-point element type and allocates copies of `A` and `B` (and of `C` if `β ≠ 0`).

Each level splits the matrices into the scheme's blocks and runs its
[`SchemeProgram`](@ref); blocks below the cut-off are multiplied with `mul!` (BLAS for
`Float32`, `Float64` and their complex types). Exact element types give the exact product:

```jldoctest
julia> A = Rational{BigInt}[i // (i + j) for i in 1:5, j in 1:5];

julia> B = Rational{BigInt}[j - i for i in 1:5, j in 1:5];

julia> C = similar(A);

julia> fastmul!(C, A, B; cutoff = 1) == A * B   # Strassen–Winograd, peeling the odd row and column
true
```
"""
function fastmul!(C::AbstractMatrix, A::AbstractMatrix, B::AbstractMatrix,
                  plan::FastMulPlan{T}, α = true, β = false; scaling::Symbol = :none) where {T}
    _check_sizes(C, A, B)
    (size(A)..., size(B, 2)) == plan.dims ||
        throw(DimensionMismatch("the plan is for sizes $(plan.dims) as (M, K, N), got " *
                                "$((size(A)..., size(B, 2)))"))
    eltype(C) == T ||
        throw(ArgumentError("the plan is for element type $T, but C has $(eltype(C))"))
    _check_scaling(scaling, T)
    αT, βT = convert(T, α), convert(T, β)
    # As in `mul!`, α = 0 does not read A and B: their combinations could overflow, and
    # 0 * Inf is NaN.
    iszero(αT) && return _scale!(C, βT)
    scaling === :none || return _fastmul_scaled!(C, A, B, plan, αT, βT, scaling)
    _fastmul_level!(_blockview(C), _blockview(A), _blockview(B), αT, βT, plan, 1)
    return C
end

function fastmul!(C::AbstractMatrix, A::AbstractMatrix, B::AbstractMatrix, α = true,
                  β = false; scheme = strassen_winograd(), scaling::Symbol = :none, kwargs...)
    _check_sizes(C, A, B)
    plan = _plan_fastmul(scheme, similar(C, eltype(C), 0, 0), size(A, 1), size(A, 2), size(B, 2);
                         kwargs...)
    return fastmul!(C, A, B, plan, α, β; scaling)
end

"""
    fastmul(A, B; scheme = strassen_winograd(), scaling = :none, cutoff, maxdepth, cse = true)
    fastmul(A, B, plan::FastMulPlan; scaling = :none)

`A B` by recursive fast matrix multiplication, in the promoted element type of `A` and `B`;
see [`fastmul!`](@ref) and [`plan_fastmul`](@ref).

```jldoctest
julia> A = [1 2 3; 4 5 6; 7 8 9; 1 0 1]; B = [1 0; 0 1; 1 1];

julia> fastmul(A, B; cutoff = 1) == A * B
true
```

Integer element types work with schemes whose coefficients are integers; a scheme with
other coefficients (such as [`dps48`](@ref)) is refused with an `ArgumentError` rather
than computed in another type.
"""
function fastmul(A::AbstractMatrix, B::AbstractMatrix; kwargs...)
    T = promote_type(eltype(A), eltype(B))
    C = similar(A, T, size(A, 1), size(B, 2))
    return fastmul!(C, A, B; kwargs...)
end

function fastmul(A::AbstractMatrix, B::AbstractMatrix, plan::FastMulPlan{T};
                 scaling::Symbol = :none) where {T}
    C = similar(A, T, size(A, 1), size(B, 2))
    return fastmul!(C, A, B, plan; scaling)
end
