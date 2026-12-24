# Records of plans and measured results as JSON files, for comparing machines and versions.

const _RECORD_VERSION = 1      # raise it when a field changes its meaning or goes away

"""
    scheme_hash(s::BilinearScheme) -> String

SHA-256 (hexadecimal) of the format and the exact coefficients of `s`, which identifies a
scheme whatever its name, coefficient type or source file. Schemes that differ only in the
order or the scaling of their products have different hashes.

The hashed text is the line `"n,m,p"` followed by one line for each column of `U`, then of
`V`, then of `W`, with the entries written `num/den` in lowest terms and separated by single
spaces; every line ends with a newline.

```jldoctest
julia> scheme_hash(strassen())[1:16]
"50029dade632ead8"

julia> scheme_hash(strassen()) == scheme_hash(strassen_winograd())
false
```
"""
function scheme_hash(s::BilinearScheme)
    io = IOBuffer()
    println(io, join(s.format, ','))
    for X in (s.U, s.V, s.W), col in eachcol(X)
        join(io, (string(numerator(x), '/', denominator(x)) for x in _Exact.(col)), ' ')
        println(io)
    end
    return bytes2hex(SHA.sha256(take!(io)))
end
scheme_hash(s::ReducedScheme) = scheme_hash(s.scheme)

"""
    save_record(file, plan::FastMulPlan; times, mul_times, error, scaling = :none, model, label)
    save_record(io::IO, plan::FastMulPlan; kwargs...)

Write a JSON record of `plan`, of the machine and, if given, of measured results. Returns
`file`. An existing file is not overwritten: an `ArgumentError` is thrown.

The record holds

- `record`, `record_version`: `"BilinearSchemes.jl"` and the version of this layout, $(_RECORD_VERSION);
- `versions`: of the package and of Julia;
- `machine`: processor, architecture, operating system, number of hardware threads, Julia
  threads, BLAS libraries (file names) and BLAS threads;
- `problem`: `M`, `K`, `N` and the element type;
- `plan`: kind of matrix, cut-off, threads for the additions, workspace, `scaling`, and for each
  level the scheme's name, format, rank and [`scheme_hash`](@ref), the problem size at that
  level, the block additions and how they are shared (`sharing`: `"none"`, `"greedy"` for this
  package's own, or the name of a published program); `leaf` is the size of the
  blocks given to `mul!`. A plan without levels is `mul!` itself;
- `model`: the [`CostModel`](@ref) given as `model`;
- `results`: what you measured: `times` and `mul_times`, vectors of run times in seconds of the
  plan and of `mul!` on the same inputs, and `error`, normwise in units of `eps(T)`;
- `label`: a text of yours, for example the kind of input or the GPU.

What is not given is `null`. The versions and the machine are those of the session that
writes the record, so write it in the session that made the measurement, with the same number
of BLAS threads. No user name, host name, path or date is recorded, except what you put
yourself in `label` or in the name of a scheme.

```julia
plan = plan_fastmul(:auto, A, B)
fastmul!(C, A, B, plan); mul!(C, A, B)                    # compile first
times = [@elapsed(fastmul!(C, A, B, plan)) for _ in 1:5]
mul_times = [@elapsed(mul!(C, A, B)) for _ in 1:5]
save_record("run1.json", plan; times, mul_times, model = cost_model(Float64), label = "normal")
```
"""
function save_record(file::AbstractString, plan::FastMulPlan; kwargs...)
    text = sprint(io -> save_record(io, plan; kwargs...))
    ispath(file) && throw(ArgumentError("$file exists; records are not overwritten"))
    write(file, text)
    return file
end

function save_record(io::IO, plan::FastMulPlan; kwargs...)
    println(io, JSON.json(_record(plan; kwargs...); pretty = 2))
    return nothing
end

_checked_times(::Nothing, _) = nothing
function _checked_times(t, name)
    v = t isa Real ? [Float64(t)] : collect(Float64, t)
    !isempty(v) && all(x -> isfinite(x) && x > 0, v) ||
        throw(ArgumentError("$name must be positive, finite times in seconds"))
    return v
end

function _record(plan::FastMulPlan{T,V}; times = nothing, mul_times = nothing,
                 error::Union{Nothing,Real} = nothing, scaling::Symbol = :none,
                 model::Union{Nothing,CostModel} = nothing,
                 label::Union{Nothing,AbstractString} = nothing) where {T,V}
    scaling === :none || _check_scaling(scaling, T)
    error === nothing || (isfinite(error) && error >= 0) ||
        throw(ArgumentError("error must be finite and ≥ 0, got $error"))
    M, K, N = plan.dims
    levels = map(zip(plan.programs, plan.levels)) do (p, dims)
        (scheme = p.name, format = p.format, rank = count(op -> op isa MultiplyOp, p.ops),
         sha256 = p.scheme_hash, problem = dims, additions = addition_count(p).total, sharing = p.sharing)
    end
    leaf = isempty(plan.programs) ? plan.dims : last(plan.levels) .÷ last(plan.programs).format
    return (
        record = "BilinearSchemes.jl",
        record_version = _RECORD_VERSION,
        label = label,
        versions = (package = string(pkgversion(@__MODULE__)), julia = string(VERSION)),
        machine = (cpu = Sys.CPU_NAME, arch = string(Sys.ARCH), os = string(Sys.KERNEL),
                   hardware_threads = Sys.CPU_THREADS, julia_threads = Threads.nthreads(),
                   blas = [basename(l.libname) for l in BLAS.get_config().loaded_libs],
                   blas_threads = BLAS.get_num_threads()),
        problem = (M = M, K = K, N = N, eltype = string(T)),
        plan = (array = _arrayname(V), cutoff = plan.cutoff, threads = plan.threads,
                workspace = workspace_length(plan), scaling = string(scaling),
                levels = levels, leaf = leaf),
        model = model === nothing ? nothing :
                (sizes = model.sizes, rates = model.rates, addtime = model.addtime),
        results = (times = _checked_times(times, "times"),
                   mul_times = _checked_times(mul_times, "mul_times"),
                   error = error === nothing ? nothing : Float64(error)),
    )
end

# Name of the array type behind the plan's blocks: "Array", "CuArray", "ZZMatrix", …
_arrayname(::Type{<:SubArray{<:Any,<:Any,P}}) where {P} = _arrayname(P)
_arrayname(::Type{V}) where {V} = string(nameof(V))
