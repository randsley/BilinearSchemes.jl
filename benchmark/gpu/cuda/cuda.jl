# GPU part of the performance study on an NVIDIA GPU: fastmul! through CUDA.jl, against
# CUDA.jl's own mul! (cuBLAS) with the same element type. Same design as ../metal.jl: no GPU
# code in the package; block additions are broadcasts, leaf products cuBLAS.
#
#   julia --project=benchmark/gpu/cuda -e "using Pkg; Pkg.instantiate()"     # once
#   julia --project=benchmark/gpu/cuda benchmark/gpu/cuda/cuda.jl --smoke    # 2 minutes: checks the setup
#   julia --project=benchmark/gpu/cuda benchmark/gpu/cuda/cuda.jl            # the study (about an hour)
#
# Options: --sizes=1024,2048 --types=Float64,Float32,Float16 --methods=mul!,... --cutoffs=...
# --out=path.csv. `ratio` is against a mul! timed just before each scheme. Appends to benchmark/results/<cpu>-cuda.csv (columns of ../metal.jl:
# `err` is ‖Ĉ − AB‖_F / (‖A‖_F ‖B‖_F) in units of eps(T) against a Float64 product on the
# CPU), and writes the GPU, driver and CUDA versions to <cpu>-cuda.txt. Every timed run ends
# with CUDA.synchronize(). Sizes whose matrices and workspace would not fit in the GPU's
# free memory are skipped. Float32 runs in CUDA.jl's default math mode (no TF32), recorded
# in the .txt file.
using BilinearSchemes
using LinearAlgebra
using CUDA
using Printf
using Random

opts = Dict(split(a[3:end], '=', limit = 2) for a in ARGS if startswith(a, "--") && occursin('=', a))
const SMOKE = "--smoke" in ARGS
const TYPES = [eval(Symbol(t)) for t in split(get(opts, "types", "Float64,Float32,Float16"), ',')]
const SIZES = parse.(Int, split(get(opts, "sizes", SMOKE ? "1024,2048" : "1024,2048,4096,8192,16384"), ','))
const RESULTS = joinpath(@__DIR__, "..", "..", "results")
const OUT = get(opts, "out", joinpath(RESULTS, (SMOKE ? "smoke-" : "") * Sys.CPU_NAME * "-cuda.csv"))
const METHODS = haskey(opts, "methods") ? split(opts["methods"], ',') : nothing
const CUTOFFS = haskey(opts, "cutoffs") ? parse.(Int, split(opts["cutoffs"], ',')) :
                SMOKE ? [512] : [256, 512, 1024, 2048, 4096]
wanted(name) = METHODS === nothing || name in METHODS

const SCHEMES = [("Strassen–Winograd", strassen_winograd()),
                 ("Strassen", strassen()),
                 ("48 accurate_261", dps48(:accurate_261)),
                 ("48 accurate_261 + SW", [dps48(:accurate_261), strassen_winograd()]),
                 # Control: the same blocks through the same driver with no fast arithmetic,
                 # so any gain it shows comes from blocking (only run when asked for).
                 ("classical 2x2x2 (control)", classical_scheme(2, 2, 2))]

# Before timing, run f for at least `warmup` seconds. A laptop GPU changes power state on its
# own: diagnose.jl (RTX 3080 Laptop, 2026-12-10) saw stretches of seconds in which every
# product ran at about 1 TFLOP/s instead of 9–50, whatever its memory layout, typically after
# the GPU had been idle (here: while the CPU computes the reference product). Hence also the
# ratio: each scheme's time is divided by a mul! timed just before it, not once per size.
function besttime(f; warmup = 3.0, mintime = 1.0, minruns = 3, maxruns = 200)
    t0 = time()
    while true
        f(); CUDA.synchronize()
        time() - t0 >= warmup && break
    end
    ts = Float64[]
    while length(ts) < minruns || (sum(ts) < mintime && length(ts) < maxruns)
        push!(ts, @elapsed (f(); CUDA.synchronize()))
    end
    return minimum(ts)
end

# A, B, C plus at most about 1.5 N² of workspace for these schemes, with a margin.
fits(T, N) = 5.0 * N^2 * sizeof(T) < 0.9 * CUDA.free_memory()

function describe()
    CUDA.functional() || error("CUDA.functional() is false: no usable NVIDIA GPU or driver")
    io = IOBuffer()
    dev = CUDA.device()
    println(io, "GPU: ", CUDA.name(dev), ", ", round(CUDA.totalmem(dev) / 2^30, digits = 1), " GiB")
    println(io, "CPU: ", Sys.cpu_info()[1].model, " (", Sys.CPU_NAME, ")")
    println(io, "Julia ", VERSION, ", ", Sys.MACHINE)
    println(io, "CUDA math mode: ", CUDA.math_mode())
    CUDA.versioninfo(io)
    return String(take!(io))
end

function run_study()
    info = describe()
    print(info)
    mkpath(RESULTS)
    SMOKE || write(joinpath(RESULTS, Sys.CPU_NAME * "-cuda.txt"), info)
    newfile = !isfile(OUT)
    io = open(OUT, "a")
    newfile && println(io, "julia,blas,threads,type,N,method,cutoff,cse,levels,time,gflops,ratio,err")
    env = (string(VERSION), "cuBLAS ($(CUDA.name(CUDA.device())))", 0)
    rng = Xoshiro(20261209)
    for T in TYPES, N in SIZES
        if !fits(T, N)
            @printf("\n%s N = %d: skipped (needs about %.1f GiB of GPU memory)\n", T, N, 5.0 * N^2 * sizeof(T) / 2^30)
            continue
        end
        A = randn(rng, Float32, N, N); B = randn(rng, Float32, N, N)
        ref = Float64.(A) * Float64.(B)
        nA, nB = norm(Float64.(A)), norm(Float64.(B))
        Ad, Bd = CuArray(T.(A)), CuArray(T.(B)); Cd = similar(Ad)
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
            (SMOKE || big) && METHODS === nothing && (name != "Strassen–Winograd" || !cse) && continue
            seen = Set{Int}()
            for c in CUTOFFS
                2c <= N || continue
                big && c < 2048 && continue
                plan = plan_fastmul(s, Ad, Bd; cutoff = c, cse)
                d = length(plan.programs)
                (d == 0 || d in seen) && continue
                push!(seen, d)
                tm = besttime(() -> mul!(Cd, Ad, Bd))      # baseline next to the scheme
                t = besttime(() -> fastmul!(Cd, Ad, Bd, plan))
                e = norm(Float64.(Array(Cd)) - ref) / (nA * nB) / eps(T)
                @printf("  %-22s cse=%-5s cutoff %5d, %d level(s): %.4f s, %6.0f GFLOP/s, %.3f × mul! (%.4f s), error %.2f eps\n",
                        name, cse, c, d, t, flops / t / 1e9, t / tm, tm, e)
                println(io, join((env..., T, N, "\"$name\"", c, cse, d, t, flops / t / 1e9,
                                  t / tm, e), ','))
                flush(io)
                plan = nothing; GC.gc(); CUDA.reclaim()   # free the workspace before the next plan
            end
        end
        Ad = Bd = Cd = nothing; GC.gc(); CUDA.reclaim()
    end
    close(io)
    SMOKE && println("\nSmoke test done; results in ", OUT, " (not for the docs). Now run without --smoke.")
end

run_study()
