# Automatic plan selection: plan_fastmul(:auto, …) and fastmul_candidates.

"""
    CostModel(sizes, rates, addtime)

Machine parameters for the time model of [`fastmul_candidates`](@ref): `rates[i]` is the
speed of `mul!` (flop/s, counting `2mkn` flops) on square matrices of size `sizes[i]`
(interpolated in log–log between sizes, constant outside them), and `addtime` the time in
seconds per element of one block addition. Measured by default ([`cost_model`](@ref): under
a second for BLAS types with one BLAS thread, up to a few seconds with several); give one to
make the choice reproducible.
"""
struct CostModel
    sizes::Vector{Int}
    rates::Vector{Float64}
    addtime::Float64
    function CostModel(sizes, rates, addtime)
        length(sizes) == length(rates) >= 1 ||
            throw(ArgumentError("sizes and rates must have the same, nonzero length"))
        issorted(sizes) || throw(ArgumentError("sizes must be increasing"))
        (all(>(0), rates) && addtime >= 0) ||
            throw(ArgumentError("rates must be positive and addtime ≥ 0"))
        return new(collect(Int, sizes), collect(Float64, rates), Float64(addtime))
    end
end

function _rate(m::CostModel, n::Real)
    s, r = m.sizes, m.rates
    n <= s[1] && return r[1]
    n >= s[end] && return r[end]
    i = searchsortedlast(s, n)
    t = (log(n) - log(s[i])) / (log(s[i+1]) - log(s[i]))
    return exp((1 - t) * log(r[i]) + t * log(r[i+1]))
end

_multime(m::CostModel, a, k, b) = 2.0 * a * k * b / _rate(m, cbrt(float(a) * k * b))

const _MODELS = Dict{Tuple{DataType,Int},CostModel}()
const _MODELS_LOCK = ReentrantLock()

function _besttime(f, budget)
    f()
    t = Inf
    start = time()
    while true
        t = min(t, @elapsed f())
        time() - start > budget && return t
    end
end

# Fastest of three products of size n, in flop/s.
function _largerate(::Type{T}, n) where {T}
    A, B, C = ones(T, n, n), ones(T, n, n), zeros(T, n, n)
    return 2.0 * n^3 / minimum(@elapsed(mul!(C, A, B)) for _ in 1:3)
end

function _measure_model(::Type{T}) where {T}
    sizes = Int[]
    rates = Float64[]
    n = 64
    while n <= 1024
        A, B, C = ones(T, n, n), ones(T, n, n), zeros(T, n, n)
        t = _besttime(() -> mul!(C, A, B), 0.02)
        push!(sizes, n)
        push!(rates, 2.0 * n^3 / t)
        t > 0.05 && break      # slow element type: the rate no longer depends on n
        n *= 2
    end
    # With several BLAS threads the speed can still change a lot above 1024 (on an AMD Ryzen
    # with 8 threads it rose by half up to 4096, and without these sizes the plans chosen were
    # up to 1.7 times slower than `mul!`). A size expected to take over 4 s in all is left out.
    if T <: LinearAlgebra.BlasFloat && BLAS.get_num_threads() > 1
        for n in (2048, 4096)
            3 * 2.0 * n^3 / rates[end] > 4 && break
            push!(rates, _largerate(T, n))
            push!(sizes, n)
        end
    end
    return CostModel(sizes, rates, _measure_addtime(T))
end

# Seconds per element of one block addition: one level of Strassen–Winograd with its products
# left out, so exactly the additions of the recursion, with their strides and memory traffic.
# For BLAS types the matrices are larger than the processor's caches (32 MB or more each), as
# in the products where a fast scheme pays: additions of blocks that fit in the cache are
# several times faster on some machines and would make extra levels look too cheap.
function _measure_addtime(::Type{T}) where {T}
    n = !(T <: LinearAlgebra.BlasFloat) ? 128 : sizeof(T) <= 4 ? 4096 : 2048
    A, B, C = ones(T, n, n), ones(T, n, n), zeros(T, n, n)
    plan = plan_fastmul(strassen_winograd(), A, B; maxdepth = 1, cutoff = 1)
    prog, slots = plan.programs[1], plan.slots[1]
    CV, AV, BV = _blockview(C), _blockview(A), _blockview(B)
    t = _besttime(0.1) do
        run_program!(CV, AV, BV, prog, slots; product! = _noproduct!)
    end
    return t / (addition_count(prog).total * (n ÷ 2)^2)
end
_noproduct!(D, X, Y, α, β) = D

# Measured models are kept between sessions for BLAS element types, in a Scratch.jl space
# (removed by Pkg.gc() once the package is uninstalled). ENV["FMM_MODEL_CACHE"] overrides the
# directory (tests). One file per configuration; `_MODEL_VERSION` changes with the
# measurement or its factors, so old files are ignored.
const _MODEL_VERSION = 3
_model_cache() = get(() -> @get_scratch!("costmodel"), ENV, "FMM_MODEL_CACHE")

function _model_path(::Type{T}) where {T}
    libs = join((basename(l.libname) for l in BLAS.get_config().loaded_libs), '+')
    name = join((Sys.CPU_NAME, libs, BLAS.get_num_threads(), T, "julia$VERSION",
                 "v$_MODEL_VERSION"), '-')
    return joinpath(_model_cache(), replace(name, r"[^A-Za-z0-9._+-]" => "_") * ".json")
end

# The stored model, or nothing if there is none or it cannot be read.
function _load_model(path::AbstractString)
    isfile(path) || return nothing
    try
        d = JSON.parsefile(path)
        return CostModel(Int[x for x in d["sizes"]], Float64[x for x in d["rates"]],
                         Float64(d["addtime"]))
    catch
        return nothing
    end
end

# Best effort: a read-only depot must not stop a multiplication.
function _store_model(path::AbstractString, m::CostModel)
    try
        mkpath(dirname(path))
        tmp, io = mktemp(dirname(path))
        try
            write(io, JSON.json(Dict("sizes" => m.sizes, "rates" => m.rates,
                                     "addtime" => m.addtime)))
            close(io)
            mv(tmp, path; force = true)
        finally
            isopen(io) && close(io)
            isfile(tmp) && rm(tmp)
        end
    catch err
        @debug "could not store the cost model" path err
    end
    return nothing
end

"""
    cost_model(T; refresh = false) -> CostModel

The [`CostModel`](@ref) used by `plan_fastmul(:auto, …)` for element type `T` on this
machine. It is measured on first use and reused for the session; for `Float32`, `Float64` and
their complex types it is also stored on disk, for each processor, BLAS library, BLAS thread
count and Julia version, and reused in later sessions. `refresh = true` measures again and
replaces the stored model: use it if the first measurement ran on a busy machine, or on a
laptop on battery.
"""
function cost_model(::Type{T}; refresh::Bool = false) where {T}
    key = (T, BLAS.get_num_threads())
    return lock(_MODELS_LOCK) do
        refresh || !haskey(_MODELS, key) || return _MODELS[key]
        persist = T <: LinearAlgebra.BlasFloat
        stored = persist && !refresh ? _load_model(_model_path(T)) : nothing
        m = stored === nothing ? _measure_model(T) : stored
        persist && stored === nothing && _store_model(_model_path(T), m)
        return _MODELS[key] = m
    end
end

# Error model: normwise error (units of eps(T), ‖Ĉ − C‖_F / (‖A‖_F ‖B‖_F)) of a plan ≈
# E0 · Π over levels of the scheme's factor, fitted on the accuracy study at cut-off 64
# (docs/src/accuracy.md, table B: within a factor of 1.3 on normal data and 1.9 on
# uniform [0,1] data for fast schemes at that cut-off). With fewer levels and larger blocks
# the error on uniform [0,1] data can be 3 times the prediction (4 for `mul!`), and on skewed
# or sparse nonnegative data Strassen–Winograd's error grows faster per level than
# `:nonnegative` says (docs: acc-nonnegative). `:general` takes the larger of the two for
# every scheme.
const _ERROR_MODEL = Dict(
    :normal => (e0 = 0.14, factor = Dict("Strassen" => 1.47, "Strassen–Winograd" => 1.94,
                                         "DPS 4x4x4:48 accurate_261" => 1.55)),
    :nonnegative => (e0 = 0.46, factor = Dict("Strassen" => 1.92, "Strassen–Winograd" => 1.27,
                                              "DPS 4x4x4:48 accurate_261" => 2.04)),
)
function _errormodel(inputs::Symbol)
    inputs === :general || haskey(_ERROR_MODEL, inputs) ||
        throw(ArgumentError("inputs must be :general, :normal or :nonnegative, got :$inputs"))
    inputs === :general || return _ERROR_MODEL[inputs]
    n, p = _ERROR_MODEL[:normal], _ERROR_MODEL[:nonnegative]
    return (e0 = max(n.e0, p.e0), factor = Dict(k => max(v, p.factor[k]) for (k, v) in n.factor))
end

# Candidate scheme sequences (the last one repeats below).
_auto_schemes() = [("Strassen–Winograd", [strassen_winograd()]),
                   ("Strassen", [strassen()]),
                   ("48 accurate_261", [dps48(:accurate_261)]),
                   ("48 accurate_261 + SW", [dps48(:accurate_261), strassen_winograd()])]

const _MIN_LEAF = 32

# The candidate :auto takes: the fastest feasible one, but `mul!` unless the predicted gain
# over it is at least _MIN_GAIN. Smaller predicted gains are within the model's error, and in
# the validation most of them were losses (docs: Performance, Automatic selection).
const _MIN_GAIN = 0.03
function _autochoice(cands)
    best = cands[findfirst(c -> c.feasible, cands)]
    classical = cands[findfirst(c -> c.levels == 0, cands)]
    return best.time > (1 - _MIN_GAIN) * classical.time ? classical : best
end

"""
    fastmul_candidates(T, M, K, N; maxerror = nothing, memory = nothing, inputs = :general,
                       model = cost_model(T), cse = true)
    fastmul_candidates(A, B; kwargs...)

The plans `plan_fastmul(:auto, …)` chooses from (the fastest feasible one, or `mul!` if the
predicted gain over it is under $(round(Int, 100 * _MIN_GAIN))%), for an `M × K` times
`K × N` product with element type `T`, as a vector of named tuples sorted by predicted time:
`(method, schemes, levels, time, error, workspace, feasible)`. `time` is predicted in seconds
from `model` (see [`CostModel`](@ref)); `error` is the predicted normwise error
`‖Ĉ − AB‖_F / (‖A‖_F ‖B‖_F)` in units of `eps(T)`, from the accuracy study (see the
Accuracy page): a rough estimate, not a bound. In our tests the measured error was up to 3
times larger for fast schemes and 4 times for `mul!` (uniform [0,1] data, few levels), and
often much smaller;
`workspace` the number of elements of the plan's workspace; `feasible` whether the
candidate meets `maxerror` and `memory`. `mul!` is the fallback and always marked feasible,
even if its predicted `error` is above `maxerror`; compare `error` with your limit to see
whether it is met. The candidates are `mul!` (no levels), and 1 or more
levels of Strassen, Strassen–Winograd, `dps48(:accurate_261)`, and `accurate_261` at the top
with Strassen–Winograd below, down to blocks of at least $(_MIN_LEAF).

`inputs` selects the error model: `:normal` (entries of both signs, like normal random
data), `:nonnegative` (entries ≥ 0 of similar size, like uniform [0,1] data), or `:general`,
the larger of the two for each scheme. For skewed or sparse nonnegative data use `:general`:
`:nonnegative` predicts too small an error for several levels of Strassen–Winograd there.
None of them covers badly scaled inputs: see the `scaling` keyword of
[`fastmul!`](@ref).
"""
function fastmul_candidates(::Type{T}, M::Integer, K::Integer, N::Integer;
                            maxerror::Union{Nothing,Real} = nothing,
                            memory::Union{Nothing,Integer} = nothing,
                            inputs::Symbol = :general, model::CostModel = cost_model(T),
                            cse::Bool = true) where {T}
    min(M, K, N) >= 0 || throw(ArgumentError("sizes must be ≥ 0, got ($M, $K, $N)"))
    em = _errormodel(inputs)
    ok(e, w) = (maxerror === nothing || e <= maxerror) && (memory === nothing || w <= memory)
    out = NamedTuple{(:method, :schemes, :levels, :time, :error, :workspace, :feasible),
                     Tuple{String,Vector{BilinearScheme},Int,Float64,Float64,Int,Bool}}[]
    push!(out, (method = "mul!", schemes = BilinearScheme[], levels = 0,
                time = _multime(model, M, K, N), error = em.e0, workspace = 0, feasible = true))
    for (name, schemes) in _auto_schemes()
        progs = try
            [SchemeProgram{T}(s; cse) for s in schemes]
        catch err
            err isa ArgumentError || rethrow()
            continue               # coefficients not representable in T (integer types)
        end
        dims = (Int(M), Int(K), Int(N))
        calls = 1                   # block products at the current level
        addt = 0.0
        work = 0
        err = em.e0
        level = 0
        while true
            prog = progs[min(level + 1, length(progs))]
            n, m, p = prog.format
            a, k, b = dims[1] ÷ n, dims[2] ÷ m, dims[3] ÷ p
            min(a, k, b) >= _MIN_LEAF || break
            c = addition_count(prog)
            addt += calls * model.addtime * (c.A * a * k + c.B * k * b + c.C * a * b)
            work += prog.nslots[1] * a * k + prog.nslots[2] * k * b + prog.nslots[3] * a * b
            err *= em.factor[prog.name]
            calls *= rank(schemes[min(level + 1, length(schemes))])
            dims = (a, k, b)
            level += 1
            t = addt + calls * _multime(model, a, k, b)
            push!(out, (method = name, schemes = BilinearScheme[s for s in schemes],
                        levels = level, time = t, error = err, workspace = work,
                        feasible = ok(err, work)))   # mul! (levels 0) is always feasible
        end
    end
    sort!(out; by = c -> c.time)
    return out
end

function fastmul_candidates(A::AbstractMatrix, B::AbstractMatrix; kwargs...)
    _check_inner(A, B)
    return fastmul_candidates(promote_type(eltype(A), eltype(B)), size(A, 1), size(A, 2),
                              size(B, 2); kwargs...)
end

function _plan_auto(proto::AbstractMatrix{T}, M, K, N; maxerror = nothing, memory = nothing,
                    inputs::Symbol = :general, model::Union{Nothing,CostModel} = nothing,
                    cse::Bool = true, threads::Integer = 1) where {T}
    _oncpu(typeof(proto)) ||
        throw(ArgumentError(":auto supports CPU arrays only; choose a scheme for GPU arrays"))
    cands = fastmul_candidates(T, M, K, N; maxerror, memory, inputs, cse,
                               model = model === nothing ? cost_model(T) : model)
    best = _autochoice(cands)
    best.levels == 0 && return _plan_fastmul(strassen_winograd(), proto, M, K, N;
                                             maxdepth = 0, cse, threads)
    return _plan_fastmul(best.schemes, proto, M, K, N; maxdepth = best.levels, cutoff = _MIN_LEAF,
                         cse, threads)
end
