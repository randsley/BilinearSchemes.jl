# Recursive block driver: a plan (programs and workspace for every level of one problem
# size), dynamic peeling of sizes that do not divide, cut-off to `mul!` (BLAS for floats).

# Every matrix the recursion sees (blocks of the inputs, slots, peeled strips) is a view of
# one type: a view of a view of a `Matrix` (or of a GPU array) with unit ranges is again a
# view of the parent. So the recursive calls all have one signature, which Julia 1.10 needs
# to compile the recursion without dynamic dispatch (and its allocations) at every level.
# On the CPU that type is `_BlockView{T}`; a plan for another array type (a GPU array) uses
# the view type of that array, and its slots are made with `similar` from the inputs.
const _BlockView{T} = SubArray{T,2,Matrix{T},Tuple{UnitRange{Int},UnitRange{Int}},false}
# `view` of a GPU array over all of it may return the array type itself (Metal.jl does), while
# block views are `SubArray`s; constructing the `SubArray` directly gives one type for both.
_blockview(X::AbstractMatrix) = _oncpu(X) ? view(X, 1:size(X, 1), 1:size(X, 2)) :
                                            SubArray(X, (1:size(X, 1), 1:size(X, 2)))
_slot(proto::AbstractMatrix{T}, a, b) where {T} = _blockview(fill!(similar(proto, T, a, b), zero(T)))

"""
    FastMulPlan{T,V}

Everything [`fastmul!`](@ref) needs to multiply an `M × K` by a `K × N` matrix with element
type `T` without allocating: the compiled program for each recursion level and its
workspace, whose blocks are views of type `V` (views of `Matrix{T}` on the CPU, of a GPU
array type, or of an AbstractAlgebra/Nemo matrix type). Build one with [`plan_fastmul`](@ref) and reuse it for every product of that
size and array type.

Fields: `dims = (M, K, N)`; `programs[ℓ]`, the [`SchemeProgram`](@ref) applied at level `ℓ`;
`levels[ℓ]`, the problem size `(M, K, N)` at level `ℓ`; `slots[ℓ]`, the workspace of level
`ℓ`; `cutoff`; `threads`, the number of tasks for the block additions. Below the last level, blocks are multiplied with `mul!`.
"""
struct FastMulPlan{T,V}
    dims::NTuple{3,Int}
    programs::Vector{SchemeProgram{T}}
    levels::Vector{NTuple{3,Int}}
    slots::Vector{NTuple{3,Vector{V}}}
    cutoff::Int
    threads::Int
end


function Base.show(io::IO, p::FastMulPlan{T}) where {T}
    M, K, N = p.dims
    print(io, "FastMulPlan{", T, "} for ", M, "×", K, " times ", K, "×", N, ": ",
          length(p.programs), length(p.programs) == 1 ? " level" : " levels")
    isempty(p.programs) || print(io, " (", join(unique(q.name for q in p.programs), ", "), ")")
    print(io, ", cutoff ", p.cutoff, ", workspace ", workspace_length(p), " elements")
end

"""
    workspace_length(plan::FastMulPlan) -> Int

Number of elements of type `T` in the plan's preallocated workspace, over all levels.
"""
workspace_length(p::FastMulPlan) = sum((sum(length, s; init = 0) for lvl in p.slots for s in lvl);
                                       init = 0)

# Default cut-off: a problem is split only if every block after the split has at least
# `cutoff` rows and columns. From the performance study (docs/src/performance.md, Apple M1,
# OpenBLAS): with one BLAS thread the best cut-off for Float32/64 was 256-512, with four
# threads 1024-2048, since a multithreaded leaf needs a larger block to keep every thread
# busy. With 8 threads (AMD Ryzen) the rule's 2048 was the best cut-off tried for N >= 4096.
_default_cutoff(::Type{<:LinearAlgebra.BlasFloat}) =
    (n = BLAS.get_num_threads(); n == 1 ? 512 : 256 * n)
_default_cutoff(::Type) = 64    # BigFloat: best at 64 for N = 128 and 256 (Performance page)

_program(s::Union{BilinearScheme,ReducedScheme}, ::Type{T}, cse) where {T} = SchemeProgram{T}(s; cse)
_program(p::SchemeProgram{T}, ::Type{T}, cse) where {T} = p
_program(p::SchemeProgram{S}, ::Type{T}, cse) where {S,T} =
    throw(ArgumentError("program \"$(p.name)\" has coefficient type $S, but the plan's " *
                        "element type is $T; pass the scheme instead"))

"""
    plan_fastmul(scheme, T, M, K, N; cutoff, maxdepth = typemax(Int), cse = true,
                 threads = 1)
    plan_fastmul(scheme, A, B; kwargs...)
    plan_fastmul(:auto, A, B; maxerror = nothing, memory = nothing, inputs = :general, model, cse = true, threads = 1)

Plan the recursive product of an `M × K` by a `K × N` matrix with element type `T` (or of
`A` and `B`, with `T` their promoted element type). The first form plans for `Matrix`; the
second allocates the workspace with `similar(A, …)`, so a plan for GPU arrays (Metal.jl,
CUDA.jl) keeps its workspace on the GPU. On a GPU the block combinations are broadcasts
and the leaf products are the array type's own `mul!`; there is no default cut-off tuned
for GPUs yet, so pass `cutoff`. `scheme` is a [`BilinearScheme`](@ref),
a [`SchemeProgram`](@ref), or a vector of them, one per recursion level (the last is
repeated: `[dps48(:accurate), strassen_winograd()]` applies ⟨4,4,4⟩:48 once, then
Strassen–Winograd).

A level is added while `maxdepth` allows and every block after the split would have at
least `cutoff` rows and columns. Sizes that do not divide are peeled: the scheme runs on
the largest divisible leading part and the leftover strips are multiplied with `mul!`.
The default cut-off comes from the performance study on an Apple M1 with OpenBLAS
(see the Performance page): for BLAS element types 512 with one BLAS thread and 256 per
thread otherwise, read when the plan is built; 64 for other element types. The best value
depends on the machine and the BLAS library, so pass `cutoff` to tune it.
`cse` is passed to [`SchemeProgram`](@ref).

With `:auto` (CPU arrays only, opt-in) the scheme, the number of levels and the cut-off are
chosen: the plan predicted to be fastest (`mul!` unless the predicted gain over it is at
least 3%) among those whose predicted normwise error is at
most `maxerror` (in units of `eps(T)`, relative to `‖A‖_F ‖B‖_F`) and whose workspace is at
most `memory` elements. If none is, the plan is `mul!`, even if its own predicted error is
above `maxerror`: there is nothing more accurate to choose. There is no default error limit.
The predictions come from a model of this machine, measured on first use ([`cost_model`](@ref)), and
from the accuracy study for the chosen `inputs` class; [`fastmul_candidates`](@ref) lists
every candidate with its predictions, so the choice can be checked. `fastmul(A, B; scheme =
:auto)` takes the same keywords.

`threads` is the number of tasks for the block additions on the CPU: blocks of at least
2^15 elements have their columns split over that many Julia threads (start Julia with
`-t`). The leaf products use the BLAS library's own threads, set with
`BLAS.set_num_threads`; the two never run at the same time. With threads the result is the
same bit for bit, but those additions allocate a little. The default, 1, keeps `fastmul!`
allocation-free; whether more threads pay depends on the machine's memory bandwidth per
core (none on an Apple M1, see the Performance page).
"""
function plan_fastmul(scheme, ::Type{T}, M::Integer, K::Integer, N::Integer;
                      kwargs...) where {T}
    return _plan_fastmul(scheme, Matrix{T}(undef, 0, 0), M, K, N; kwargs...)
end

function _plan_fastmul(scheme::Symbol, proto::AbstractMatrix, M::Integer, K::Integer,
                       N::Integer; kwargs...)
    scheme === :auto ||
        throw(ArgumentError("the only scheme given by name is :auto, got :$scheme"))
    return _plan_auto(proto, M, K, N; kwargs...)
end

function _plan_fastmul(scheme, proto::AbstractMatrix{T}, M::Integer, K::Integer, N::Integer;
                       cutoff::Integer = _default_cutoff(T), maxdepth::Integer = typemax(Int),
                       cse::Bool = true, threads::Integer = 1) where {T}
    min(M, K, N) >= 0 || throw(ArgumentError("sizes must be ≥ 0, got ($M, $K, $N)"))
    cutoff >= 1 || throw(ArgumentError("cutoff must be ≥ 1, got $cutoff"))
    maxdepth >= 0 || throw(ArgumentError("maxdepth must be ≥ 0, got $maxdepth"))
    threads >= 1 || throw(ArgumentError("threads must be ≥ 1, got $threads"))
    schemes = scheme isa AbstractVector ? scheme : [scheme]
    isempty(schemes) && throw(ArgumentError("no scheme given"))
    cache = Dict{Int,SchemeProgram{T}}()
    programs = SchemeProgram{T}[]
    levels = NTuple{3,Int}[]
    V = typeof(_slot(proto, 0, 0))
    slots = NTuple{3,Vector{V}}[]
    dims = (Int(M), Int(K), Int(N))
    while length(programs) < maxdepth
        i = min(length(programs) + 1, length(schemes))
        prog = get!(() -> _program(schemes[i], T, cse), cache, i)
        n, m, p = prog.format
        a, k, b = dims[1] ÷ n, dims[2] ÷ m, dims[3] ÷ p
        min(a, k, b) >= cutoff || break
        (n, m, p) == (1, 1, 1) && throw(ArgumentError(
            "scheme \"$(prog.name)\" has format ⟨1,1,1⟩, which does not reduce the problem; " *
            "it cannot be used as a recursion level"))
        push!(programs, prog)
        push!(levels, dims)
        push!(slots, (V[_slot(proto, a, k) for _ in 1:prog.nslots[1]],
                      V[_slot(proto, k, b) for _ in 1:prog.nslots[2]],
                      V[_slot(proto, a, b) for _ in 1:prog.nslots[3]]))
        dims = (a, k, b)
    end
    return FastMulPlan{T,V}((Int(M), Int(K), Int(N)), programs, levels, slots, Int(cutoff),
                            Int(threads))
end

function plan_fastmul(scheme, A::AbstractMatrix, B::AbstractMatrix; kwargs...)
    _check_inner(A, B)
    T = promote_type(eltype(A), eltype(B))
    return _plan_fastmul(scheme, similar(A, T, 0, 0), size(A, 1), size(A, 2), size(B, 2);
                         kwargs...)
end

# The product used by the program at level ℓ: recurse into level ℓ + 1.
struct _RecursiveProduct{P}
    plan::P
    level::Int
end
(r::_RecursiveProduct)(D, X, Y, α, β) = _fastmul_level!(D, X, Y, α, β, r.plan, r.level)

# C ← β C + α A B at level ℓ of the plan. Everything below the plan's last level is a leaf.
function _fastmul_level!(C, A, B, α, β, plan::FastMulPlan, ℓ::Int)
    ℓ > length(plan.programs) && return _leafmul!(C, A, B, α, β)
    prog = plan.programs[ℓ]
    n, m, p = prog.format
    M, K = size(A)
    N = size(B, 2)
    Md, Kd, Nd = M - M % n, K - K % m, N - N % p
    C1 = view(C, 1:Md, 1:Nd)
    _run_program!(C1, view(A, 1:Md, 1:Kd), view(B, 1:Kd, 1:Nd), prog, plan.slots[ℓ], α, β,
                  _RecursiveProduct(plan, ℓ + 1), plan.threads)
    # Peeling: the K strip as a rank-(K − Kd) update, then the bottom rows and right
    # columns of C in full.
    Kd < K && _leafmul!(C1, view(A, 1:Md, Kd+1:K), view(B, Kd+1:K, 1:Nd), α, true)
    Md < M && _leafmul!(view(C, Md+1:M, 1:N), view(A, Md+1:M, 1:K), view(B, 1:K, 1:N), α, β)
    Nd < N && _leafmul!(view(C, 1:Md, Nd+1:N), view(A, 1:Md, 1:K), view(B, 1:K, Nd+1:N), α, β)
    return C
end
