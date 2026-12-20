# GPU part of the performance study: fastmul! on the Apple GPU through Metal.jl, against
# Metal's own mul! (Metal Performance Shaders) with the same element type.
#
#   julia --project=benchmark/gpu benchmark/gpu/metal.jl [--sizes=1024,2048] [--types=Float32,Float16]
#       [--methods=mul!,classical 2x2x2 (control)] [--cutoffs=2048,4096] [--out=path.csv]
#
# Appends to benchmark/results/<cpu>-metal.csv, with the columns of performance.jl plus
# `err`: the normwise error ‖Ĉ − AB‖_F / (‖A‖_F ‖B‖_F) in units of eps(T), against a Float64
# product on the CPU. Every timed run ends with Metal.synchronize(), so the time is the
# GPU's, not the launch's. Apple GPUs have no Float64.
using BilinearSchemes
using LinearAlgebra
using Metal
using Printf
using Random

opts = Dict(split(a[3:end], '=', limit = 2) for a in ARGS if startswith(a, "--") && occursin('=', a))
const TYPES = [eval(Symbol(t)) for t in split(get(opts, "types", "Float32,Float16"), ',')]
const SIZES = parse.(Int, split(get(opts, "sizes", "1024,2048,4096,8192,16384"), ','))
const OUT = get(opts, "out", joinpath(@__DIR__, "..", "results", Sys.CPU_NAME * "-metal.csv"))
const METHODS = haskey(opts, "methods") ? split(opts["methods"], ',') : nothing
const CUTOFFS = haskey(opts, "cutoffs") ? parse.(Int, split(opts["cutoffs"], ',')) : [256, 512, 1024, 2048, 4096]
wanted(name) = METHODS === nothing || name in METHODS

const SCHEMES = [("Strassen–Winograd", strassen_winograd()),
                 ("Strassen", strassen()),
                 ("48 accurate_261", dps48(:accurate_261)),
                 ("48 accurate_261 + SW", [dps48(:accurate_261), strassen_winograd()]),
                 # Control: the same blocks through the same driver with no fast arithmetic,
                 # so any gain it shows comes from blocking (only run when asked for).
                 ("classical 2x2x2 (control)", classical_scheme(2, 2, 2))]

function besttime(f; mintime = 1.0, minruns = 3, maxruns = 15)
    f(); Metal.synchronize()
    ts = Float64[]
    while length(ts) < minruns || (sum(ts) < mintime && length(ts) < maxruns)
        push!(ts, @elapsed (f(); Metal.synchronize()))
    end
    return minimum(ts)
end

relerr(C, ref, A, B, T) = norm(Float64.(Array(C)) - ref) / (norm(A) * norm(B)) / eps(T)

function run_study()
    mkpath(dirname(OUT))
    newfile = !isfile(OUT)
    io = open(OUT, "a")
    newfile && println(io, "julia,blas,threads,type,N,method,cutoff,cse,levels,time,gflops,ratio,err")
    dev = Metal.device()
    env = (string(VERSION), "Metal MPS ($(dev.name))", 0)
    println("Julia ", env[1], ", ", env[2])
    rng = Xoshiro(20261209)
    for T in TYPES, N in SIZES
        A = randn(rng, Float32, N, N); B = randn(rng, Float32, N, N)
        ref = Float64.(A) * Float64.(B)
        nA, nB = norm(Float64.(A)), norm(Float64.(B))
        Ad, Bd = MtlArray(T.(A)), MtlArray(T.(B)); Cd = similar(Ad)
        flops = 2.0 * N^3
        t0 = besttime(() -> mul!(Cd, Ad, Bd))
        e0 = norm(Float64.(Array(Cd)) - ref) / (nA * nB) / eps(T)
        @printf("\n%s N = %d: mul! %.4f s, %.0f GFLOP/s, error %.2f eps\n", T, N, t0, flops / t0 / 1e9, e0)
        println(io, join((env..., T, N, "mul!", 0, "", 0, t0, flops / t0 / 1e9, 1.0, e0), ','))
        flush(io)
        big = N >= 16384
        for (name, s) in SCHEMES, cse in (true, false)
            wanted(name) || continue
            METHODS === nothing && startswith(name, "classical") && continue
            # Without sharing only for Strassen–Winograd; at the largest size only the best.
            !cse && name != "Strassen–Winograd" && continue
            big && METHODS === nothing && (name != "Strassen–Winograd" || !cse) && continue
            seen = Set{Int}()
            for c in CUTOFFS
                2c <= N || continue
                big && c < 2048 && continue
                plan = plan_fastmul(s, Ad, Bd; cutoff = c, cse)
                d = length(plan.programs)
                (d == 0 || d in seen) && continue
                push!(seen, d)
                t = besttime(() -> fastmul!(Cd, Ad, Bd, plan))
                e = norm(Float64.(Array(Cd)) - ref) / (nA * nB) / eps(T)
                @printf("  %-22s cse=%-5s cutoff %5d, %d level(s): %.4f s, %6.0f GFLOP/s, %.3f × mul!, error %.2f eps\n",
                        name, cse, c, d, t, flops / t / 1e9, t / t0, e)
                println(io, join((env..., T, N, "\"$name\"", c, cse, d, t, flops / t / 1e9,
                                  t / t0, e), ','))
                flush(io)
                plan = nothing; GC.gc()            # free the GPU workspace before the next plan
            end
        end
        Ad = Bd = Cd = nothing; GC.gc()
    end
    close(io)
end

run_study()
