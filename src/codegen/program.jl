# A scheme compiled to a program: an ordered list of block operations over numbered
# workspace slots, run by a small interpreter. One program runs one recursion level; the
# driver supplies what a product does (a `mul!` at a leaf, or a recursive call).

# Operand references: `+i` is block `i` of the input (column-major block index, as in the
# scheme's U, V rows), `-s` is workspace slot `s` of the same side.

"""
    CombineOp{T}

`slot ← Σ coefs[t] ⋅ operand(srcs[t])` on side `side` (`1` for `A`, `2` for `B`). Sources are
input blocks (`> 0`) or slots (`< 0`) of the same side.
"""
struct CombineOp{T}
    side::Int
    slot::Int
    srcs::Vector{Int}
    coefs::Vector{T}
end

"""
    MultiplyOp{T}

`dest ← α ⋅ operand(a) ⋅ operand(b)`, or `dest ← dest + α ⋅ operand(a) ⋅ operand(b)` when
`overwrite` is false. `dest > 0` is a block of `C` (column-major block index), `dest < 0` an
output slot: a product slot, or an output temporary the product is added to.
"""
struct MultiplyOp{T}
    a::Int
    b::Int
    alpha::T
    dest::Int
    overwrite::Bool
end

"""
    AccumulateOp{T}

`dest ← coef ⋅ slot(src)`, or `dest ← dest + coef ⋅ slot(src)` when `overwrite` is false,
with `src` an output slot (a product or a finished output temporary) and `dest` as in
[`MultiplyOp`](@ref).
"""
struct AccumulateOp{T}
    src::Int
    dest::Int
    coef::T
    overwrite::Bool
end

const _ProgramOp{T} = Union{CombineOp{T},MultiplyOp{T},AccumulateOp{T}}

const _FloatLike = Union{AbstractFloat,Complex{<:AbstractFloat}}

# The exact coefficient x in type T; an error if T cannot hold it. Values that fit in Int go
# through Int or Rational{Int}, which more number types can convert from.
function _coefin(::Type{T}, x::_Exact, name) where {T}
    small = all(v -> typemin(Int) < v <= typemax(Int), (numerator(x), denominator(x)))
    y = try
        if isinteger(x)
            convert(T, small ? Int(numerator(x)) : numerator(x))
        else
            convert(T, small ? Rational{Int}(x) : x)
        end
    catch err
        err isa InexactError || rethrow()
        throw(ArgumentError("scheme \"$name\" needs the coefficient $x, which $T cannot hold"))
    end
    T <: _FloatLike && (!isfinite(y) || iszero(y) != iszero(x)) &&
        throw(ArgumentError("scheme \"$name\" needs the coefficient $x, which overflows or " *
                            "underflows in $T"))
    return y
end

# Move powers of 2 beyond 2^±_BALANCE_BITS from the columns of U and V to W: the same scheme,
# exactly, but the combinations of blocks stay near the size of the blocks.
const _BALANCE_BITS = 10
function _balance!(U, V, W)
    for X in (U, V), q in axes(X, 2)
        c = maximum(abs, view(X, :, q))
        iszero(c) && continue
        e = ndigits(numerator(c); base = 2) - ndigits(denominator(c); base = 2)
        abs(e) > _BALANCE_BITS || continue
        f = _Exact(2)^e
        X[:, q] ./= f
        W[:, q] .*= f
    end
    return nothing
end

"""
    SchemeProgram{T}(s::BilinearScheme; cse = true)
    SchemeProgram(s::BilinearScheme, T::Type; cse = true)
    SchemeProgram(s::ReducedScheme, T::Type; cse = true)

One recursion level of the scheme `s` compiled to a straight-line program over blocks with
coefficients of type `T`: linear combinations of `A` and `B` blocks into workspace slots,
products, and accumulation into `C` blocks.

With `cse = true` common subexpressions are shared first, separately in `U`, `V` and `W`,
by greedy pair-sharing as in Benson & Ballard's generator [Benson2015](@cite): the pair of
terms that occurs most often (up to a common factor) becomes a temporary, and the search
repeats. Strassen–Winograd then takes its 15 additions (24 without), see
[`addition_count`](@ref). Sharing changes the order of the floating-point additions, and
shared temporaries need workspace of their own: products are then ordered greedily to keep
few of them alive at once, but the ⟨4,4,4⟩:48 schemes still need 15 to 29 block-sized slots
per side, against one without sharing.

A [`ReducedScheme`](@ref) brings its own shared temporaries, which are used as published
instead of the greedy ones; only the order of the products and the slots are chosen here.

Temporaries are assigned to as few slots as their lifetimes allow, an operand that is a
single block is used in place (its coefficient folded into the product), and a product that
feeds one `C` block or output temporary is written straight into it.

The scheme is verified first; an `ArgumentError` is thrown if it fails, if `T` is an
integer type and a coefficient is not an integer (silently promoting would change the
element type of the result), or if a coefficient of the program overflows or underflows in
`T`. Coefficients are combined exactly and converted to `T` last. For floating-point `T`, a
product whose `A` or `B` coefficients are all very large or very small (beyond about
2^±$(_BALANCE_BITS)) is first rescaled by powers of 2, with the inverse factor in `W`.

```jldoctest
julia> prog = SchemeProgram(strassen_winograd(), Float64)
SchemeProgram{Float64} "Strassen–Winograd" ⟨2,2,2⟩: 7 products, 15 additions, 2 + 2 + 2 slots

julia> SchemeProgram(strassen_winograd(), Float64; cse = false)
SchemeProgram{Float64} "Strassen–Winograd" ⟨2,2,2⟩: 7 products, 24 additions, 1 + 1 + 1 slots

julia> A = rand(4, 4); B = rand(4, 4);

julia> run_program(prog, A, B) ≈ A * B
true
```
"""
struct SchemeProgram{T}
    name::String
    format::NTuple{3,Int}
    ops::Vector{_ProgramOp{T}}
    nslots::NTuple{3,Int}     # A-side, B-side and output slots
    sharing::String           # of the additions: "none", "greedy" or the name of a published program
    scheme_hash::String       # of the scheme it was compiled from (records)
end

SchemeProgram(s::Union{BilinearScheme,ReducedScheme}, ::Type{T}; cse::Bool = true) where {T} =
    SchemeProgram{T}(s; cse)

function SchemeProgram{T}(s::BilinearScheme; cse::Bool = true) where {T}
    isvalid_scheme(s) ||
        throw(ArgumentError("scheme \"$(s.name)\" does not verify; refusing to compile it"))
    if T <: Integer
        for X in (s.U, s.V, s.W), x in X
            isinteger(x) ||
                throw(ArgumentError("scheme \"$(s.name)\" has the non-integer coefficient $x, " *
                                    "which an integer element type $T cannot hold"))
        end
    end
    # Exact arithmetic up to the finished operations: products of coefficients can leave the
    # range of T (or of the scheme's own type) although the final coefficient does not.
    U, V, W = Matrix{_Exact}(s.U), Matrix{_Exact}(s.V), Matrix{_Exact}(s.W)
    T <: _FloatLike && _balance!(U, V, W)
    share(rows, nvars) = cse ? _cse(rows, nvars) : (_Terms[], rows)
    r = rank(s)
    forms = (share([_sparse_column(U, q) for q in 1:r], size(U, 1)),
             share([_sparse_column(V, q) for q in 1:r], size(V, 1)),
             share([_sparse_row(W, i) for i in axes(W, 1)], r))
    return _compile(T, s, forms, cse ? "greedy" : "none")
end

function SchemeProgram{T}(s::ReducedScheme; cse::Bool = true) where {T}
    cse || return SchemeProgram{T}(s.scheme; cse)
    isvalid_scheme(s.scheme) ||
        throw(ArgumentError("scheme \"$(s.scheme.name)\" does not verify; refusing to compile it"))
    return _compile(T, s.scheme, ntuple(k -> (s.temps[k], s.rows[k]), 3), s.source)
end

# The program for scheme `s` from its linear forms: for A, B and C the shared temporaries
# and the rows over inputs and temporaries, as `_cse` returns them.
function _compile(::Type{T}, s::BilinearScheme, forms, sharing::String) where {T}
    _coef(x) = _coefin(T, x, s.name)
    r = rank(s)

    # Stage 1, input sides: single-assignment temporaries. Each side's temporaries are
    # numbered 1, 2, …: first the shared pairs from CSE, then one per product operand of more
    # than one term. A definition is (srcs, coefs), srcs > 0 input blocks, < 0 temporaries.
    defs = (Tuple{Vector{Int},Vector{T}}[], Tuple{Vector{Int},Vector{T}}[])
    operand = Matrix{Int}(undef, 2, r)     # ref per side and product
    scale = ones(_Exact, r)
    for side in 1:2
        nvars = size(side == 1 ? s.U : s.V, 1)
        temps, rows = forms[side]
        any(isempty, rows) &&
            throw(ArgumentError("scheme \"$(s.name)\" has a product with a zero factor"))
        tref(v) = v <= nvars ? v : -(v - nvars)
        def(terms) = ([tref(v) for (v, _) in terms], T[_coef(c) for (_, c) in terms])
        foreach(t -> push!(defs[side], def(t)), temps)
        for q in 1:r
            if length(rows[q]) == 1
                v, c = rows[q][1]
                operand[side, q] = tref(v)
                scale[q] *= c
            else
                push!(defs[side], def(rows[q]))
                operand[side, q] = -length(defs[side])
            end
        end
    end

    # Output side: C blocks (and output temporaries) as combinations of products, products
    # numbered 1:r and output temporaries r+1:r+nt. Products and temporaries are pushed to
    # their consumers as soon as they are complete.
    nC = size(s.W, 1)
    wtemps, wrows = forms[3]
    any(isempty, wrows) && throw(ArgumentError("scheme \"$(s.name)\" never writes some block of C"))
    nt = length(wtemps)
    consumers = [Tuple{Int,_Exact}[] for _ in 1:r+nt]   # (dest, coef): dest > 0 C block, < 0 node
    pending = zeros(Int, nt)
    for (k, t) in enumerate(wtemps), (v, c) in t
        push!(consumers[v], (-(r + k), c))
        pending[k] += 1
    end
    for i in 1:nC, (v, c) in wrows[i]
        push!(consumers[v], (i, c))
    end

    # Stage 2: schedule (definitions on demand, products in order) and allocate slots.
    lastuse = (zeros(Int, length(defs[1])), zeros(Int, length(defs[2])))
    order = Tuple{Symbol,Int,Int}[]        # (:def, side, temp) or (:mul, q, 0)
    defined = (falses(length(defs[1])), falses(length(defs[2])))
    function define!(side, t)
        defined[side][t] && return
        for src in defs[side][t][1]
            src < 0 && define!(side, -src)
        end
        push!(order, (:def, side, t))
        defined[side][t] = true
    end
    for q in (sharing != "none" ? _product_order(defs, operand, consumers, pending) : (1:r))
        for side in 1:2
            operand[side, q] < 0 && define!(side, -operand[side, q])
        end
        push!(order, (:mul, q, 0))
    end
    for (pos, (kind, x, t)) in enumerate(order)
        if kind === :def
            for src in defs[x][t][1]
                src < 0 && (lastuse[x][-src] = pos)
            end
        else
            for side in 1:2
                o = operand[side, x]
                o < 0 && (lastuse[side][-o] = pos)
            end
        end
    end
    slotof = (zeros(Int, length(defs[1])), zeros(Int, length(defs[2])))
    free = (Int[], Int[], Int[])
    nslot = [0, 0, 0]
    takeslot!(side) = isempty(free[side]) ? (nslot[side] += 1) : pop!(free[side])
    function release!(side, pos, refs)
        for o in refs
            o < 0 && lastuse[side][-o] == pos && push!(free[side], slotof[side][-o])
        end
    end
    ops = _ProgramOp{T}[]
    written = falses(nC)
    oslot = zeros(Int, nt)                 # output slot of each output temporary, 0 if none
    # Reference for a write to `d`, and whether it overwrites (first write).
    function destref!(d)
        if d > 0
            ow = !written[d]
            written[d] = true
            return d, ow
        end
        k = -d - r
        oslot[k] != 0 && return -oslot[k], false
        oslot[k] = takeslot!(3)
        return -oslot[k], true
    end
    # A term has reached `d`; when an output temporary is complete, push it on and free it.
    function arrived!(d)
        d > 0 && return
        k = -d - r
        (pending[k] -= 1) == 0 || return
        for (d2, c) in consumers[r+k]
            ref, ow = destref!(d2)
            push!(ops, AccumulateOp{T}(oslot[k], ref, _coef(c), ow))
            arrived!(d2)
        end
        push!(free[3], oslot[k])
    end
    for (pos, (kind, x, t)) in enumerate(order)
        if kind === :def
            # Take a slot before releasing the sources, so a slot is never both read and
            # written by one operation.
            slot = takeslot!(x)
            slotof[x][t] = slot
            srcs, coefs = defs[x][t]
            push!(ops, CombineOp{T}(x, slot,
                                    [o > 0 ? o : -slotof[x][-o] for o in srcs], coefs))
            release!(x, pos, srcs)
        else
            q = x
            ref(side) = (o = operand[side, q]; o > 0 ? o : -slotof[side][-o])
            cons = consumers[q]
            if length(cons) == 1
                d, c = cons[1]
                dref, ow = destref!(d)
                push!(ops, MultiplyOp{T}(ref(1), ref(2), _coef(scale[q] * c), dref, ow))
                arrived!(d)
            elseif length(cons) > 1
                ps = takeslot!(3)
                push!(ops, MultiplyOp{T}(ref(1), ref(2), _coef(scale[q]), -ps, true))
                for (d, c) in cons
                    dref, ow = destref!(d)
                    push!(ops, AccumulateOp{T}(ps, dref, _coef(c), ow))
                    arrived!(d)
                end
                push!(free[3], ps)
            end
            release!(1, pos, (operand[1, q],))
            release!(2, pos, (operand[2, q],))
        end
    end
    all(written) || throw(ArgumentError("scheme \"$(s.name)\" never writes some block of C"))
    return SchemeProgram{T}(s.name, s.format, ops, (nslot[1], nslot[2], nslot[3]), sharing,
                            scheme_hash(s))
end

# Order of the products when temporaries are shared: greedily, the product that opens the
# fewest new temporaries net of those it lets go (input temporaries whose last use it is,
# output temporaries it completes), lowest index on ties. Products in the scheme's order
# would keep a shared temporary alive from its first use to its last, which for the
# ⟨4,4,4⟩:48 schemes means dozens of block-sized slots.
function _product_order(defs, operand, consumers, pending)
    r = size(operand, 2)
    uses = map(defs) do d
        u = zeros(Int, length(d))
        for (srcs, _) in d, o in srcs
            o < 0 && (u[-o] += 1)
        end
        u
    end
    for q in 1:r, side in 1:2
        o = operand[side, q]
        o < 0 && (uses[side][-o] += 1)
    end
    defined = map(d -> falses(length(d)), defs)
    pending = copy(pending)
    opened = falses(length(pending))
    done = falses(r)
    order = Int[]
    # Apply product q to the state, returning the change in the number of live temporaries.
    # `log` records every change, so that a product that was only tried can be undone.
    log = Tuple{Int,Int}[]        # (1 or 2, t): use of t; (3 or 4, t): t defined; (5, k), (6, k)
    function use!(side, t)
        uses[side][t] -= 1
        push!(log, (side, t))
        return uses[side][t] == 0 ? -1 : 0
    end
    function define!(side, t)
        defined[side][t] && return 0
        defined[side][t] = true
        push!(log, (2 + side, t))
        delta = 1
        for o in defs[side][t][1]
            o < 0 && (delta += define!(side, -o) + use!(side, -o))
        end
        return delta
    end
    function arrive!(d)
        d > 0 && return 0
        k, delta = -d - r, 0
        if !opened[k]
            opened[k] = true
            push!(log, (5, k))
            delta += 1
        end
        pending[k] -= 1
        push!(log, (6, k))
        pending[k] == 0 || return delta
        for c in consumers[r+k]
            delta += arrive!(c[1])
        end
        return delta - 1
    end
    function step!(q)
        empty!(log)
        delta = 0
        for side in 1:2
            o = operand[side, q]
            o < 0 && (delta += define!(side, -o) + use!(side, -o))
        end
        for c in consumers[q]
            delta += arrive!(c[1])
        end
        return delta
    end
    function undo!()
        for (kind, t) in log
            kind <= 2 ? (uses[kind][t] += 1) :
            kind <= 4 ? (defined[kind-2][t] = false) :
            kind == 5 ? (opened[t] = false) : (pending[t] += 1)
        end
    end
    for _ in 1:r
        best, bestdelta = 0, typemax(Int)
        for q in 1:r
            done[q] && continue
            d = step!(q)
            undo!()
            d < bestdelta && ((best, bestdelta) = (q, d))
        end
        step!(best)
        done[best] = true
        push!(order, best)
    end
    return order
end

LinearAlgebra.rank(p::SchemeProgram) = count(op -> op isa MultiplyOp, p.ops)

"""
    addition_count(p::SchemeProgram) -> NamedTuple

Block additions the program performs at one level, with any sharing of common
subexpressions it was compiled with: `A` and `B` for the operand combinations, `C` for the
outputs (every write that adds into a `C` block or an output temporary instead of
overwriting it), and `total`. Coefficients other than `±1` are folded into the additions and
products, so there is no separate count of scalings. Without sharing the counts equal those
of [`addition_count`](@ref)`(s)` for the scheme.

```jldoctest
julia> addition_count(SchemeProgram(strassen_winograd(), Float64))
(A = 4, B = 4, C = 7, total = 15)

julia> addition_count(SchemeProgram(strassen_winograd(), Float64; cse = false))
(A = 7, B = 7, C = 10, total = 24)
```
"""
function addition_count(p::SchemeProgram)
    a = b = c = 0
    for op in p.ops
        if op isa CombineOp
            op.side == 1 ? (a += length(op.srcs) - 1) : (b += length(op.srcs) - 1)
        else
            c += !op.overwrite
        end
    end
    return (A = a, B = b, C = c, total = a + b + c)
end

function Base.show(io::IO, p::SchemeProgram{T}) where {T}
    n, m, k = p.format
    print(io, "SchemeProgram{", T, "} \"", p.name, "\" ⟨", n, ",", m, ",", k, "⟩: ",
          rank(p), " products, ", addition_count(p).total, " additions, ",
          p.nslots[1], " + ", p.nslots[2], " + ", p.nslots[3], " slots")
end

# The same program with every coefficient mapped by `f` to type `E`. Used for rings whose
# elements need their parent to be built (AbstractAlgebra/Nemo), where `convert(E, c)` does
# not exist: the extension compiles the program over Rational{BigInt} and maps it here.
_mapop(f, o::CombineOp, ::Type{E}) where {E} =
    CombineOp{E}(o.side, o.slot, o.srcs, E[f(c) for c in o.coefs])
_mapop(f, o::MultiplyOp, ::Type{E}) where {E} =
    MultiplyOp{E}(o.a, o.b, f(o.alpha), o.dest, o.overwrite)
_mapop(f, o::AccumulateOp, ::Type{E}) where {E} =
    AccumulateOp{E}(o.src, o.dest, f(o.coef), o.overwrite)
_mapcoefs(f, p::SchemeProgram, ::Type{E}) where {E} =
    SchemeProgram{E}(p.name, p.format, _ProgramOp{E}[_mapop(f, o, E) for o in p.ops], p.nslots,
                     p.sharing, p.scheme_hash)

# Program for the ring `R` (an AbstractAlgebra ring); methods in the AbstractAlgebra extension.
function _ringprogram end

# Block `idx` (column-major block index) of X split into `rows` block rows of size h × w.
function _block(X, idx, rows, h, w)
    i, j = _blockindex(idx, rows)
    return view(X, (i-1)*h+1:i*h, (j-1)*w+1:j*w)
end

# Arrays in CPU memory: a `Array`, or a view of one. Anything else (a GPU array or a view of
# one) must not be indexed element by element or passed to CPU BLAS.
# Decided from the type alone, so the compiler removes the check (Julia 1.10 did not fold a
# version that called `parent`, and allocated on every leaf product).
_oncpu(::Type{<:Array}) = true
_oncpu(::Type{<:SubArray{<:Any,<:Any,P}}) where {P} = _oncpu(P)
_oncpu(::Type) = false
@inline _oncpu(x) = _oncpu(typeof(x))

# dst ← Σ coefs[t] ⋅ operand(srcs[t]), where an operand is a block of X (h × w blocks, `rows`
# block rows) or a slot. On the CPU: one column at a time, so each column of dst stays in
# cache while every term is added: one write of dst, one read of each source. Branching on
# the operand kind keeps each inner loop on one concrete array type, with no allocation.
# Elsewhere (GPU arrays): one fused broadcast over all the terms, a single kernel.
function _combine!(dst, X, rows, h, w, slots, srcs, coefs)
    _oncpu(dst) || return _combine_broadcast!(dst, X, rows, h, w, slots, srcs, coefs)
    return _combine_columns!(dst, X, rows, h, w, slots, srcs, coefs, axes(dst, 2))
end

function _combine_columns!(dst, X, rows, h, w, slots, srcs, coefs, cols)
    for j in cols
        for t in eachindex(srcs)
            o, c = srcs[t], coefs[t]
            if o > 0
                _axpy_column!(dst, c, _block(X, o, rows, h, w), j, t == 1)
            else
                _axpy_column!(dst, c, slots[-o], j, t == 1)
            end
        end
    end
    return dst
end

function _combine_broadcast!(dst, X, rows, h, w, slots, srcs, coefs)
    term(t) = Broadcast.broadcasted(*, coefs[t],
                                    srcs[t] > 0 ? _block(X, srcs[t], rows, h, w) : slots[-srcs[t]])
    bc = term(1)
    for t in 2:length(srcs)
        bc = Broadcast.broadcasted(+, bc, term(t))
    end
    Broadcast.materialize!(dst, bc)
    return dst
end

function _axpy_column!(dst, c, Y, j, overwrite::Bool)
    if overwrite
        @inbounds @simd for i in axes(dst, 1)
            dst[i, j] = c * Y[i, j]
        end
    else
        @inbounds @simd for i in axes(dst, 1)
            dst[i, j] += c * Y[i, j]
        end
    end
    return dst
end

# ---- Multithreaded block additions ------------------------------------------------------
#
# The block additions are memory-bound passes that would otherwise run on one thread while
# the leaf products use every BLAS thread. On the CPU, a block with at least `_THREAD_MIN`
# elements has its columns split into contiguous chunks, one task (Julia thread) each. Each
# column is computed exactly as without threads, so the result is the same bit for bit.
# Smaller blocks, GPU arrays and AbstractAlgebra matrices take the unthreaded path, which
# allocates nothing (spawning tasks allocates a little).
const _THREAD_MIN = 2^15

_ntasks(dst, threads) =
    (threads > 1 && _oncpu(dst) && length(dst) >= _THREAD_MIN) ? min(threads, size(dst, 2)) : 1

function _oncolumns(f::F, ntasks, ncols) where {F}
    chunk = cld(ncols, ntasks)
    @sync for k in 1:ntasks
        cols = (k-1)*chunk+1:min(k*chunk, ncols)
        isempty(cols) || Threads.@spawn f(cols)
    end
    return nothing
end

function _combine_threaded!(dst, X, rows, h, w, slots, srcs, coefs, threads)
    nt = _ntasks(dst, threads)
    nt == 1 && return _combine!(dst, X, rows, h, w, slots, srcs, coefs)
    _oncolumns(cols -> _combine_columns!(dst, X, rows, h, w, slots, srcs, coefs, cols), nt,
               size(dst, 2))
    return dst
end

function _accumulate_threaded!(dst, X, α, β, threads)
    nt = _ntasks(dst, threads)
    nt == 1 && return _accumulate!(dst, X, α, β)
    _oncolumns(cols -> _accumulate!(view(dst, :, cols), view(X, :, cols), α, β), nt,
               size(dst, 2))
    return dst
end

# C ← β C; β = 0 overwrites without reading C.
function _scale!(C, β)
    iszero(β) ? fill!(C, zero(eltype(C))) : isone(β) || (C .= β .* C)
    return C
end

# dst ← β dst + α X; β = 0 overwrites without reading dst (as `mul!` does).
function _accumulate!(dst, X, α, β)
    if iszero(β)
        dst .= α .* X
    elseif isone(β)
        dst .+= α .* X
    else
        dst .= β .* dst .+ α .* X
    end
    return dst
end

_blasstrides(X) = stride(X, 1) == 1 && stride(X, 2) >= size(X, 1)

# Default product: 5-argument `mul!`, but straight to `BLAS.gemm!` for BLAS element types on
# strided arrays. On Julia 1.10, `mul!(C, A, B, α, β)` chooses an internal type from the
# run-time values of α and β, so every call dispatches dynamically and allocates; calling
# gemm! avoids that on every Julia version.
_leafmul!(D, X, Y, α, β) = mul!(D, X, Y, α, β)
function _leafmul!(D::StridedMatrix{T}, X::StridedMatrix{T}, Y::StridedMatrix{T}, α,
                   β) where {T<:LinearAlgebra.BlasFloat}
    # GPU arrays are `DenseArray`s too, so their views are `StridedMatrix`: only arrays in
    # CPU memory go to BLAS (the check is resolved at compile time).
    # A strided matrix can still skip rows or run through its columns backwards: `mul!`.
    (_oncpu(D) && _oncpu(X) && _oncpu(Y) && _blasstrides(D) && _blasstrides(X) &&
     _blasstrides(Y)) || return mul!(D, X, Y, α, β)
    return BLAS.gemm!('N', 'N', convert(T, α), X, Y, convert(T, β), D)
end

# product!(D, operand_A(oa), operand_B(ob), α, β). An operand is a view of an input block or a
# slot matrix; branching on both keeps every call on concrete types (a Union-typed operand
# would be boxed and dispatched at run time on every product).
function _multiply!(product!::F, D, A, B, oa, ob, (n, m, a, k, b), Aslots, Bslots, α,
                    β) where {F}
    if oa > 0
        X = _block(A, oa, n, a, k)
        ob > 0 ? product!(D, X, _block(B, ob, m, k, b), α, β) : product!(D, X, Bslots[-ob], α, β)
    else
        X = Aslots[-oa]
        ob > 0 ? product!(D, X, _block(B, ob, m, k, b), α, β) : product!(D, X, Bslots[-ob], α, β)
    end
    return D
end

"""
    run_program!(C, A, B, prog, slots, α = true, β = false; product! = mul!, threads = 1)

Run one level of `prog`: split `A`, `B`, `C` into blocks of the program's format, and compute
`C = β C + α A B` (5-argument `mul!` semantics; `β = 0` never reads `C`), calling
`product!(D, X, Y, α′, β′)` for each block product. `slots = (Aslots, Bslots, Pslots)` are
vectors of preallocated block-sized matrices, at least `prog.nslots` of each. The recursive
driver passes a `product!` that recurses; the default is `mul!`, or `BLAS.gemm!` directly
for BLAS element types on strided arrays. With preallocated slots the default allocates
nothing.

`α` and `β` are applied where the program writes `C`: the first write to each block scales
the old contents by `β`, and every contribution is scaled by `α`. Temporaries are not
scaled. `α = 0` never reads `A` or `B`.

The sizes must be divisible by the format, every slot must have the size of its side's
blocks (else a `DimensionMismatch`), and `C` must not share memory with `A` or `B` (an
`ArgumentError`). The slots must not share memory with each other or with the matrices;
this is not checked.

With `threads > 1`, block additions on CPU arrays of at least 2^15 elements are split by
columns over that many tasks (Julia threads); the result is the same bit for bit, and those
additions allocate a little.
"""
function run_program!(C, A, B, prog::SchemeProgram{T}, slots, α = true, β = false;
                      product!::F = _leafmul!, threads::Int = 1) where {T,F}
    _check_program(C, A, B, prog, slots)
    αT, βT = convert(T, α), convert(T, β)
    C isa AbstractMatrix && iszero(αT) && return _scale!(C, βT)
    return _run_program!(C, A, B, prog, slots, αT, βT, product!, threads)
end

function _check_inner(A, B)
    size(A, 2) == size(B, 1) || throw(DimensionMismatch("A is $(size(A)) but B is $(size(B))"))
    return nothing
end

function _check_divisible(A, B, (n, m, p))
    (size(A, 1) % n == 0 && size(A, 2) % m == 0 && size(B, 2) % p == 0) ||
        throw(DimensionMismatch("sizes $(size(A)) and $(size(B)) are not divisible by " *
                                "the format ⟨$n,$m,$p⟩"))
    return nothing
end

_sharesmemory(X, Y) = X === Y
_sharesmemory(X::AbstractArray, Y::AbstractArray) = Base.mightalias(X, Y)

function _check_program(C, A, B, prog, slots)
    _check_inner(A, B)
    size(C) == (size(A, 1), size(B, 2)) ||
        throw(DimensionMismatch("C is $(size(C)), but A B is $((size(A, 1), size(B, 2)))"))
    _check_divisible(A, B, prog.format)
    (_sharesmemory(C, A) || _sharesmemory(C, B)) &&
        throw(ArgumentError("C must not share memory with A or B"))
    n, m, p = prog.format
    a, k, b = size(A, 1) ÷ n, size(A, 2) ÷ m, size(B, 2) ÷ p
    _check_slots(slots[1], prog.nslots[1], (a, k), "A")
    _check_slots(slots[2], prog.nslots[2], (k, b), "B")
    _check_slots(slots[3], prog.nslots[3], (a, b), "output")
    return nothing
end

function _check_slots(slots, count, dims, side)
    length(slots) >= count ||
        throw(DimensionMismatch("the program needs $count $side slots, got $(length(slots))"))
    for i in 1:count
        size(slots[i]) == dims ||
            throw(DimensionMismatch("$side slot $i is $(size(slots[i])), but its blocks are $dims"))
    end
    return nothing
end

# `run_program!` without the checks, for the recursive driver, which has made them.
function _run_program!(C, A, B, prog::SchemeProgram{T}, slots, αT, βT, product!::F,
                       threads::Int) where {T,F}
    n, m, p = prog.format
    a, k, b = size(A, 1) ÷ n, size(A, 2) ÷ m, size(B, 2) ÷ p
    Aslots, Bslots, Pslots = slots
    # From a value, not the type: ring elements (AbstractAlgebra, Nemo) have no `one(T)`.
    oneT, zeroT = one(αT), zero(αT)
    for op in prog.ops
        if op isa CombineOp
            if op.side == 1
                _combine_threaded!(Aslots[op.slot], A, n, a, k, Aslots, op.srcs, op.coefs, threads)
            else
                _combine_threaded!(Bslots[op.slot], B, m, k, b, Bslots, op.srcs, op.coefs, threads)
            end
        elseif op isa MultiplyOp
            if op.dest > 0
                _multiply!(product!, _block(C, op.dest, n, a, b), A, B, op.a, op.b,
                           (n, m, a, k, b), Aslots, Bslots, op.alpha * αT,
                           op.overwrite ? βT : oneT)
            else
                _multiply!(product!, Pslots[-op.dest], A, B, op.a, op.b, (n, m, a, k, b),
                           Aslots, Bslots, op.alpha, op.overwrite ? zeroT : oneT)
            end
        else
            P = Pslots[op.src]
            if op.dest > 0
                _accumulate_threaded!(_block(C, op.dest, n, a, b), P, op.coef * αT,
                                      op.overwrite ? βT : oneT, threads)
            else
                _accumulate_threaded!(Pslots[-op.dest], P, op.coef, op.overwrite ? zeroT : oneT,
                                      threads)
            end
        end
    end
    return C
end

"""
    run_program(prog, A, B)

Allocating one-level run of `prog`: `A * B` with the program applied once and `mul!` on the
blocks. Sizes must be divisible by the format. Mainly for tests and examples; the recursive
driver is `fastmul!`.
"""
function run_program(prog::SchemeProgram{S}, A::AbstractMatrix, B::AbstractMatrix) where {S}
    n, m, p = prog.format
    _check_inner(A, B)
    _check_divisible(A, B, prog.format)
    T = promote_type(eltype(A), eltype(B), S)
    a, k, b = size(A, 1) ÷ n, size(A, 2) ÷ m, size(B, 2) ÷ p
    C = similar(A, T, size(A, 1), size(B, 2))
    slots = ([similar(A, T, a, k) for _ in 1:prog.nslots[1]],
             [similar(B, T, k, b) for _ in 1:prog.nslots[2]],
             [similar(C, T, a, b) for _ in 1:prog.nslots[3]])
    return run_program!(C, A, B, prog, slots)
end
