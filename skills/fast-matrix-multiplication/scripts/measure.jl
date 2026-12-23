# Time and error of `mul!` and of fast schemes on this machine, with random inputs.
#   julia --project=DIR measure.jl --size=N|M,K,N [--type=Float64] [--blas-threads=1]
#         [--inputs=normal|nonnegative] [--maxerror=E] [--memory-gb=G] [--runs=3] [--estimate]
# --maxerror and --memory-gb (workspace) limit what :auto may choose, as in advise.jl; the
# other methods are measured whatever the limits.
# --estimate prints the predicted running time and memory, and stops.
# Float32 and Float64 only. Methods: mul!, the plan of :auto, the default plan of fastmul
# (Strassen–Winograd), and the classical 2x2x2 scheme with the same levels as the default: the
# control, with the same blocks but no fast arithmetic.

include(joinpath(@__DIR__, "common.jl"))
using Random

# (s + c) += M (x + y), with compensated sums: accurate far beyond eps(Float64).
function accumulate!(s, c, M, x, y)
    @inbounds for j in axes(M, 2)
        xj, yj = x[j], y[j]
        @simd ivdep for i in axes(M, 1)
            a = Float64(M[i, j])
            p = a * xj
            t = s[i] + p
            z = t - s[i]
            c[i] += ((s[i] - (t - z)) + (p - z)) + fma(a, xj, -p) + a * yj
            s[i] = t
        end
    end
    return s, c
end

# ‖C − A B‖_F / (‖A‖_F ‖B‖_F) in units of eps(T), estimated without forming A B: for a random
# vector x with entries ±1, the mean of ‖(C − A B) x‖² is ‖C − A B‖_F².
function normwise_error(C, A, B::Matrix{T}; vectors = 4, rng = Xoshiro(7)) where {T}
    total = 0.0
    for _ in 1:vectors
        x = rand(rng, (-1.0, 1.0), size(B, 2))
        zx = zero(x)
        y, yc = accumulate!(zeros(size(B, 1)), zeros(size(B, 1)), B, x, zx)
        p, pc = accumulate!(zeros(size(A, 1)), zeros(size(A, 1)), A, y, yc)
        q, qc = accumulate!(zeros(size(A, 1)), zeros(size(A, 1)), C, x, zx)
        total += sum(abs2, (q .- p) .+ (qc .- pc))
    end
    return sqrt(total / vectors) / (norm(A) * norm(B)) / eps(T)
end

function main(args; io = stdout)
    o = options(args, ["size", "type", "blas-threads", "inputs", "maxerror", "memory-gb", "runs", "estimate"])
    haskey(o, "size") || error("--size is required")
    M, K, N = sizes(o["size"])
    T = elementtype(get(o, "type", "Float64"))
    T in (Float32, Float64) || error("measure.jl takes Float32 or Float64")
    haskey(o, "blas-threads") && BLAS.set_num_threads(parse(Int, o["blas-threads"]))
    inputs = Symbol(get(o, "inputs", "normal"))
    inputs in (:normal, :nonnegative) || error("--inputs must be normal or nonnegative")
    maxerror = haskey(o, "maxerror") ? parse(Float64, o["maxerror"]) : nothing
    memory = memorylimit(o, T)
    runs = parse(Int, get(o, "runs", "3"))
    runs >= 1 || error("--runs must be at least 1")

    t0 = only(c.time for c in fastmul_candidates(T, M, K, N) if c.levels == 0)
    gb = 4 * sizeof(T) * (M * K + K * N + M * N) / 1e9      # inputs, output, three workspaces
    machine(io)
    @printf(io, "About %.0f s of products (after compilation) and up to %.1f GB of memory.\n",
            4 * (runs + 1) * t0, gb)
    gb > 0.7 * Sys.total_memory() / 1e9 && error("this does not fit safely in memory; use a smaller size")
    flag(o, "estimate") && return nothing

    rng = Xoshiro(42)
    gen = inputs === :normal ? randn : rand
    A, B, C = gen(rng, T, M, K), gen(rng, T, K, N), zeros(T, M, N)
    default = plan_fastmul(strassen_winograd(), A, B)
    depth = length(default.programs)
    auto = plan_fastmul(:auto, A, B; inputs, maxerror, memory)
    methods = Pair{String,Any}["mul!" => nothing]
    push!(methods, ":auto ($(length(auto.programs)) levels$(isempty(auto.programs) ? ", i.e. mul!" : ", " * join(unique(p.name for p in auto.programs), " + ")))" => auto)
    push!(methods, "Strassen–Winograd, default ($depth levels)" => default)
    depth > 0 && push!(methods, "classical 2x2x2, control ($depth levels)" =>
                       plan_fastmul(classical_scheme(2, 2, 2), A, B; maxdepth = depth))
    run!(p) = p === nothing ? mul!(C, A, B) : fastmul!(C, A, B, p)
    times = [Float64[] for _ in methods]
    errors = Float64[]
    for (_, p) in methods                    # compiles; the results give the errors
        run!(p)
        push!(errors, normwise_error(C, A, B))
    end
    for _ in 1:runs, (t, (_, p)) in zip(times, methods)    # interleaved, so drift hits all alike
        push!(t, @elapsed run!(p))
    end
    println(io, "\nMEASURED: $M × $K times $K × $N, $T, random $(inputs === :normal ? "normal" : "uniform [0,1]") ",
            "entries, $runs runs each")
    println(io, "(fastest time; spread = slowest / fastest; error normwise, estimated, in eps($T))\n")
    best = minimum.(times)
    @printf(io, "%-52s %10s %8s %8s %8s\n", "method", "time (s)", "/ mul!", "spread", "error")
    for (i, (name, _)) in enumerate(methods)
        @printf(io, "%-52s %10.4g %8.2f %8.2f %8.2g\n", name, best[i], best[i] / best[1],
                maximum(times[i]) / best[i], errors[i])
    end
    spread = maximum(maximum(t) / minimum(t) for t in times)
    println(io, "\nRatios between 0.97 and 1.03 are ties.")
    spread > 1.1 && println(io, "Timings varied by up to $(round(100 * (spread - 1); digits = 0))%: ",
                            "close the other programs and repeat with more --runs before drawing conclusions.")
    return (; names = first.(methods), times = best, errors)
end

abspath(PROGRAM_FILE) == @__FILE__() && main(ARGS)
