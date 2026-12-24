# Fast matrix multiplication for AbstractAlgebra matrices (`MatElem`), and so for Nemo's,
# which are AbstractAlgebra matrices too: number fields, polynomial rings, finite fields,
# integers and rationals backed by FLINT.
module BilinearSchemesAbstractAlgebraExt

using BilinearSchemes: BilinearSchemes, BilinearScheme, ReducedScheme, SchemeProgram,
                       FastMulPlan, strassen_winograd
import AbstractAlgebra
using AbstractAlgebra: MatElem, base_ring, elem_type, is_unit, nrows, ncols, zero_matrix,
                       add!, sub!, mul!, zero!

const FMM = BilinearSchemes

# Ring elements are built from their parent `R`, so scheme coefficients are mapped once, when
# the program is built. A rational coefficient needs its denominator to be a unit of `R`; a
# scheme with 1/2 is refused over ℤ, ℤ[y] or in characteristic 2, as it is for `Int`.
_ringcoef(R, c::Integer, name) = R(c)
function _ringcoef(R, c::Rational, name)
    isone(denominator(c)) && return R(numerator(c))
    d = R(denominator(c))
    is_unit(d) ||
        throw(ArgumentError("scheme \"$name\" has the coefficient $c, but " *
                            "$(denominator(c)) is not a unit in $R"))
    return R(numerator(c)) * inv(d)
end
# Coefficients already in `R` (a program built for this ring) are kept; elements of another
# ring with the same element type, such as GF(7) and GF(11), are refused.
_ringcoef(R, c, name) = (c isa elem_type(R) && AbstractAlgebra.parent(c) == R) ? c :
    throw(ArgumentError("program \"$name\" has the coefficient $c of type $(typeof(c)); " *
                        "only integer and rational coefficients, or elements of $R, can be " *
                        "used in $R"))

function BilinearSchemes._ringprogram(s::Union{BilinearScheme,ReducedScheme}, R; cse::Bool = true)
    p = SchemeProgram{Rational{BigInt}}(s; cse)
    return BilinearSchemes._mapcoefs(c -> _ringcoef(R, c, p.name), p, elem_type(R))
end
function BilinearSchemes._ringprogram(p::SchemeProgram, R; cse::Bool = true)
    return BilinearSchemes._mapcoefs(c -> _ringcoef(R, c, p.name), p, elem_type(R))
end

# ---- Block operations ------------------------------------------------------------------
#
# Blocks are views of AbstractAlgebra/Nemo matrices, and every result is written through a
# view into a larger matrix. AbstractAlgebra's in-place functions may return a new object
# instead of mutating their first argument, which loses the result when that argument is a
# view. Only operations checked to update a view in place on every matrix type tested (Nemo:
# ZZ, QQ, GF(p) word-size and large, number field, ZZ[y]; AbstractAlgebra: GF(p), QQ, ZZ)
# are used: add!(D, X, Y), sub!(D, X, Y), mul!(D, X, Y), mul!(D, X, c) with D ≠ X, zero!.
# Not used: neg!, mul!(D, D, c), addmul! (wrong through a view for generic matrices, or for
# Nemo's fpMatrix: Nemocas/Nemo.jl#2501; the workaround is permanent, not waiting on a fix),
# and copyto!: on generic matrices it copies references to the elements,
# and elements such as number-field elements are mutable and updated in place by later
# operations, which then also change the source (possibly the caller's A or B). Every
# block therefore owns its elements, and a copy is zero! followed by add!.

_copy!(dst, X) = (zero!(dst); add!(dst, dst, X); dst)

# dst ← c X (dst and X distinct).
function _setscaled!(dst, X, c)
    if isone(c)
        _copy!(dst, X)
    elseif isone(-c)
        zero!(dst)
        sub!(dst, dst, X)
    else
        mul!(dst, X, c)
    end
    return dst
end

# dst ← dst + c X, with `scratch` (same size, distinct from both) for c ≠ ±1.
function _addscaled!(dst, X, c, scratch)
    if isone(c)
        add!(dst, dst, X)
    elseif isone(-c)
        sub!(dst, dst, X)
    else
        mul!(scratch, X, c)
        add!(dst, dst, scratch)
    end
    return dst
end

# The slots of each side carry one extra block at the end, never used by the program: the
# scratch for coefficients other than ±1.
function FMM._combine!(dst::MatElem, X, rows, h, w, slots, srcs, coefs)
    operand(o) = o > 0 ? FMM._block(X, o, rows, h, w) : slots[-o]
    scratch = last(slots)
    if any(o -> o < 0 && slots[-o] === dst, srcs)
        # Not produced by the built-in schemes, but a program read from a file might.
        tmp = deepcopy(dst)
        FMM._combine!(tmp, X, rows, h, w, slots, srcs, coefs)
        _copy!(dst, tmp)
        return dst
    end
    _setscaled!(dst, operand(srcs[1]), coefs[1])
    for t in 2:length(srcs)
        _addscaled!(dst, operand(srcs[t]), coefs[t], scratch)
    end
    return dst
end

# dst ← β dst + α X; β = 0 does not read dst.
function FMM._accumulate!(dst::MatElem, X, α, β)
    iszero(β) && return _setscaled!(dst, X, α)
    if !isone(β)
        _copy!(dst, dst * β)
    end
    if isone(α)
        add!(dst, dst, X)
    elseif isone(-α)
        sub!(dst, dst, X)
    else
        add!(dst, dst, X * α)
    end
    return dst
end

# Leaf product: the ring's own multiplication (FLINT for Nemo's native types, classical
# for generic matrices). D ← β D + α X Y; a temporary for the product unless D ← X Y.
function FMM._leafmul!(D::MatElem, X, Y, α, β)
    if iszero(β) && isone(α)
        mul!(D, X, Y)
    else
        FMM._accumulate!(D, X * Y, α, β)
    end
    return D
end

# ---- Generic matrices: element-level in-place arithmetic -------------------------------
#
# AbstractAlgebra's generic matrix add!/sub!/mul! are broadcasts that build a new element
# for every entry. For generic matrices (`Generic.Mat`: over number fields, polynomial
# rings, residue rings, …) each entry is instead updated with the element-level in-place
# functions, storing the value they return (AbstractAlgebra's convention: the result may
# or may not be the first argument, mutated). This is safe because every block owns its
# elements: slots come from `zero_matrix`, `fastmul!` gives `C` fresh elements on entry
# (`_own!`), and no element is ever stored in two places. Inputs are only read.

const _GMat = AbstractAlgebra.Generic.Mat

# 1 for a coefficient 1, -1 for -1, 0 otherwise: decided once per term, not per entry.
_kind(c) = isone(c) ? 1 : isone(-c) ? -1 : 0

# z ← c a when `overwrite`, else z + c a; `t` is a temporary element.
@inline function _term(z, a, c, kind, overwrite::Bool, t)
    if overwrite
        kind == 1 && return AbstractAlgebra.add!(zero!(z), a)
        kind == -1 && return AbstractAlgebra.sub!(zero!(z), a)
        return mul!(z, a, c)
    end
    kind == 1 && return AbstractAlgebra.add!(z, a)
    kind == -1 && return AbstractAlgebra.sub!(z, a)
    return AbstractAlgebra.addmul!(z, a, c, t)
end

function FMM._combine!(dst::_GMat, X, rows, h, w, slots, srcs, coefs)
    if any(o -> o < 0 && slots[-o] === dst, srcs)
        # Reads its own slot (not produced by the built-in schemes): compute into a fresh
        # block, then take over its elements (nothing else holds them).
        tmp = _view(zero_matrix(base_ring(dst), nrows(dst), ncols(dst)))
        FMM._combine!(tmp, X, rows, h, w, slots, srcs, coefs)
        dst.entries .= tmp.entries
        return dst
    end
    ops = [o > 0 ? FMM._block(X, o, rows, h, w) : slots[-o] for o in srcs]
    kinds = map(_kind, coefs)
    t = zero(base_ring(dst))
    D = dst.entries
    for j in axes(D, 2), i in axes(D, 1)
        z = D[i, j]
        for k in eachindex(ops)
            z = _term(z, ops[k].entries[i, j], coefs[k], kinds[k], k == 1, t)
        end
        D[i, j] = z
    end
    return dst
end

function FMM._accumulate!(dst::_GMat, X, α, β)
    kα = _kind(α)
    t = zero(base_ring(dst))
    D, S = dst.entries, X.entries
    if iszero(β)
        for j in axes(D, 2), i in axes(D, 1)
            D[i, j] = _term(D[i, j], S[i, j], α, kα, true, t)
        end
    else
        βone = isone(β)
        for j in axes(D, 2), i in axes(D, 1)
            z = D[i, j]
            βone || (z = mul!(z, z, β))
            D[i, j] = _term(z, S[i, j], α, kα, false, t)
        end
    end
    return dst
end

# The product itself is AbstractAlgebra's (classical, with delayed reduction); it returns
# fresh elements, which D then owns.
function FMM._leafmul!(D::_GMat, X, Y, α, β)
    if iszero(β) && isone(α)
        mul!(D, X, Y)
    else
        FMM._accumulate!(D, X * Y, α, β)
    end
    return D
end

# Give C elements of its own before writing into it in place: the caller's C may share
# element objects with other matrices (or with A and B). β = 0: fresh zeros; otherwise
# copies of the old values.
_own!(C, β) = C
function _own!(C::_GMat, β)
    E = C.entries
    if iszero(β)
        R = base_ring(C)
        for j in axes(E, 2), i in axes(E, 1)
            E[i, j] = zero(R)
        end
    else
        for j in axes(E, 2), i in axes(E, 1)
            E[i, j] = deepcopy(E[i, j])
        end
    end
    return C
end

# C ← β C without a product. Generic matrices get fresh elements, as in `_own!`.
function _scale!(C, β)
    if iszero(β)
        zero!(C)
    elseif !isone(β)
        _copy!(C, C * β)
    end
    return C
end
function _scale!(C::_GMat, β)
    iszero(β) && return _own!(C, β)
    isone(β) || (C.entries .= C.entries .* Ref(β))
    return C
end

# ---- Plans and the public API ----------------------------------------------------------

_view(X::MatElem) = view(X, 1:nrows(X), 1:ncols(X))
_slot(R, a, b) = _view(zero_matrix(R, a, b))

# Default cut-off for ring matrices; see the Performance page.
const _DEFAULT_CUTOFF = 32

function _check_ring(A, B)
    base_ring(A) == base_ring(B) ||
        throw(ArgumentError("A is over $(base_ring(A)) but B is over $(base_ring(B))"))
    return base_ring(A)
end

function FMM.plan_fastmul(scheme, A::MatElem, B::MatElem; cutoff::Integer = _DEFAULT_CUTOFF,
                          maxdepth::Integer = typemax(Int), cse::Bool = true)
    R = _check_ring(A, B)
    M, K, N = nrows(A), ncols(A), ncols(B)
    K == nrows(B) || throw(DimensionMismatch("A is $(size(A)) but B is $(size(B))"))
    cutoff >= 1 || throw(ArgumentError("cutoff must be ≥ 1, got $cutoff"))
    maxdepth >= 0 || throw(ArgumentError("maxdepth must be ≥ 0, got $maxdepth"))
    schemes = scheme isa AbstractVector ? scheme : [scheme]
    isempty(schemes) && throw(ArgumentError("no scheme given"))
    E = elem_type(R)
    V = typeof(_slot(R, 0, 0))
    cache = Dict{Int,SchemeProgram{E}}()
    programs = SchemeProgram{E}[]
    levels = NTuple{3,Int}[]
    slots = NTuple{3,Vector{V}}[]
    dims = (M, K, N)
    while length(programs) < maxdepth
        i = min(length(programs) + 1, length(schemes))
        prog = get!(() -> FMM._ringprogram(schemes[i], R; cse), cache, i)
        n, m, p = prog.format
        a, k, b = dims[1] ÷ n, dims[2] ÷ m, dims[3] ÷ p
        min(a, k, b) >= cutoff || break
        (n, m, p) == (1, 1, 1) && throw(ArgumentError(
            "scheme \"$(prog.name)\" has format ⟨1,1,1⟩, which does not reduce the problem; " *
            "it cannot be used as a recursion level"))
        push!(programs, prog)
        push!(levels, dims)
        # One extra slot per side: the scratch of `_combine!`.
        push!(slots, (V[_slot(R, a, k) for _ in 1:prog.nslots[1]+1],
                      V[_slot(R, k, b) for _ in 1:prog.nslots[2]+1],
                      V[_slot(R, a, b) for _ in 1:prog.nslots[3]]))
        dims = (a, k, b)
    end
    # Block additions on ring matrices are not threaded (threads = 1).
    return FastMulPlan{E,V}((M, K, N), programs, levels, slots, Int(cutoff), 1)
end

# :auto rests on a time model of BLAS-like products and an error model, neither of which
# describes exact rings. Its keywords (maxerror, …) are accepted so that this message appears.
function FMM.plan_fastmul(scheme::Symbol, A::MatElem, B::MatElem; kwargs...)
    scheme === :auto ||
        throw(ArgumentError("the only scheme given by name is :auto, got :$scheme"))
    throw(ArgumentError(":auto does not support matrices over rings; choose a scheme, " *
                        "for example strassen_winograd()"))
end

_ringof(plan::FastMulPlan) =
    isempty(plan.slots) ? nothing : base_ring(first(first(plan.slots))[1])
_toring(R, x::Bool) = R(Int(x))
_toring(R, x) = R(x)

function FMM.fastmul!(C::MatElem, A::MatElem, B::MatElem, plan::FastMulPlan{T}, α = true,
                      β = false) where {T}
    R = _check_ring(A, B)
    base_ring(C) == R ||
        throw(ArgumentError("C is over $(base_ring(C)) but A and B over $R"))
    S = _ringof(plan)
    (S === nothing || S == R) ||
        throw(ArgumentError("the plan is for matrices over $S, not $R"))
    ncols(A) == nrows(B) || throw(DimensionMismatch("A is $(size(A)) but B is $(size(B))"))
    size(C) == (nrows(A), ncols(B)) ||
        throw(DimensionMismatch("C is $(size(C)), but A B is $((nrows(A), ncols(B)))"))
    (C === A || C === B) && throw(ArgumentError("C must not be A or B"))
    (nrows(A), ncols(A), ncols(B)) == plan.dims ||
        throw(DimensionMismatch("the plan is for sizes $(plan.dims) as (M, K, N), got " *
                                "$((nrows(A), ncols(A), ncols(B)))"))
    αR, βR = _toring(R, α), _toring(R, β)
    iszero(αR) && (_scale!(_view(C), βR); return C)      # no products
    _own!(C, βR)
    FMM._fastmul_level!(_view(C), _view(A), _view(B), αR, βR, plan, 1)
    return C
end

function FMM.fastmul!(C::MatElem, A::MatElem, B::MatElem, α = true, β = false;
                      scheme = strassen_winograd(), kwargs...)
    plan = FMM.plan_fastmul(scheme, A, B; kwargs...)
    return FMM.fastmul!(C, A, B, plan, α, β)
end

FMM.fastmul(A::MatElem, B::MatElem; kwargs...) =
    FMM.fastmul!(zero_matrix(_check_ring(A, B), nrows(A), ncols(B)), A, B; kwargs...)
FMM.fastmul(A::MatElem, B::MatElem, plan::FastMulPlan) =
    FMM.fastmul!(zero_matrix(_check_ring(A, B), nrows(A), ncols(B)), A, B, plan)

end # module
