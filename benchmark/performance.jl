# Performance study: fastmul! against mul! with the same element type and BLAS.
#
#   julia --project=benchmark benchmark/performance.jl [options]
#
# Options:
#   --threads=1|default    BLAS threads (default: 1)
#   --types=Float64,Float32,BigFloat
#   --sizes=256,512,...    matrix sizes N (square)
#   --accelerate           use Apple Accelerate through libblastrampoline (macOS only)
#   --mkl                  use Intel MKL through libblastrampoline (x86-64 only)
#   --out=path.csv         append raw results (default: benchmark/results/<cpu>.csv, with
#                          <cpu> = Sys.CPU_NAME, and a <cpu>.txt describing the machine)
#   --methods=a,b,...      only these methods ("mul!" for the baseline, or scheme names below)
#   --cutoffs=32,64        only these cut-offs
#   --cse=true|false       only this setting of common-subexpression sharing
#
# The filters let benchmark/bigfloat.sh time every BigFloat configuration in a fresh
# process: generic `mul!` allocates about 1.5 GB per call at N = 256, and its time inside a
# long-running study (3.4 s) was nearly three times that in a fresh process (1.2 s), even
# with GC.gc() before every run. Ratios to `mul!` are then computed by report.jl from the
# baseline's own row.
#
# Every configuration is timed as the minimum over repeated runs after a warm-up run, with a
# plan built beforehand (so neither compilation nor planning is timed). Effective GFLOP/s is
# 2N³ / t for every method, so a fast scheme's rate is the classical rate it matches.
using BilinearSchemes
using LinearAlgebra
using Printf
using Random

function parse_args(args)
    opts = Dict{String,String}()
    for a in args
        startswith(a, "--") || error("unknown argument $a")
        k, v = occursin('=', a) ? split(a[3:end], '=', limit = 2) : (a[3:end], "true")
        opts[k] = v
    end
    return opts
end

const OPTS = parse_args(ARGS)
if get(OPTS, "accelerate", "false") == "true"
    @eval using AppleAccelerate
elseif get(OPTS, "mkl", "false") == "true"
    @eval using MKL
end
const THREADS = get(OPTS, "threads", "1")
THREADS == "default" || BLAS.set_num_threads(parse(Int, THREADS))
const TYPES = [eval(Symbol(t)) for t in split(get(OPTS, "types", "Float64,Float32"), ',')]
const OUT = get(OPTS, "out", joinpath(@__DIR__, "results", Sys.CPU_NAME * ".csv"))

# `gc = true` collects garbage before every run: element types such as BigFloat allocate on
# every operation (generic `mul!` allocates about 1.5 GB at N = 256), so without it a run's
# time depends on the garbage earlier runs left behind, not on the method.
function besttime(f; mintime = 1.0, minruns = 3, maxruns = 15, gc = false)
    gc && GC.gc()
    t1 = @elapsed f()                    # warm-up (also compiles)
    runs = t1 > 5 ? 2 : minruns
    ts = Float64[]
    while length(ts) < runs || (sum(ts) < mintime && length(ts) < maxruns)
        gc && GC.gc()
        push!(ts, @elapsed f())
    end
    return minimum(ts)
end

blasname() = get(OPTS, "accelerate", "false") == "true" ? "Accelerate" :
             basename(BLAS.get_config().loaded_libs[1].libname)

# A description of the machine next to its results (written once, not overwritten).
function write_machine_info(csv)
    path = splitext(csv)[1] * ".txt"
    isfile(path) && return
    open(path, "w") do io
        println(io, "CPU: ", Sys.cpu_info()[1].model, " (", Sys.CPU_NAME, "), ",
                Sys.CPU_THREADS, " logical cores")
        println(io, "Memory: ", round(Int, Sys.total_memory() / 2^30), " GB")
        println(io, "OS: ", Sys.KERNEL, " ", Sys.MACHINE)
        println(io, "Julia: ", VERSION)
    end
end

const SCHEMES = [("Strassen–Winograd", strassen_winograd()),
                 ("Strassen", strassen()),
                 ("48 accurate_261", dps48(:accurate_261)),
                 ("48 accurate_261 + SW", [dps48(:accurate_261), strassen_winograd()]),
                 # Control for generic types: the same block recursion with no fast arithmetic,
                 # so any gain it shows comes from blocking, not from the scheme.
                 ("classical 2x2x2 (control)", classical_scheme(2, 2, 2))]
const METHODS = haskey(OPTS, "methods") ? split(OPTS["methods"], ',') : nothing
wanted(name) = METHODS === nothing || name in METHODS

function cutoffs(T, N)
    haskey(OPTS, "cutoffs") && return filter(c -> 2c <= N, parse.(Int, split(OPTS["cutoffs"], ',')))
    T <: LinearAlgebra.BlasFloat ? filter(c -> 2c <= N, [64, 128, 256, 512, 1024, 2048]) :
                                   filter(c -> 2c <= N, [4, 8, 16, 32, 64])
end
csevalues() = haskey(OPTS, "cse") ? (parse(Bool, OPTS["cse"]),) : (true, false)

function sizes(T)
    haskey(OPTS, "sizes") && return parse.(Int, split(OPTS["sizes"], ','))
    T <: LinearAlgebra.BlasFloat ? [256, 512, 1024, 2048, 3000, 4096, 8192] : [64, 128, 256]
end

function run_study()
    mkpath(dirname(OUT))
    newfile = !isfile(OUT)
    io = open(OUT, "a")
    newfile && println(io, "julia,blas,threads,type,N,method,cutoff,cse,levels,time,gflops,ratio")
    write_machine_info(OUT)
    env = (string(VERSION), blasname(), BLAS.get_num_threads())
    println("Julia ", env[1], ", ", Sys.CPU_NAME, ", BLAS ", env[2], ", ", env[3], " thread(s)")
    rng = Xoshiro(20261209)
    for T in TYPES, N in sizes(T)
        # Large single-threaded cases: only the cut-offs worth checking.
        heavy = T <: LinearAlgebra.BlasFloat && N >= 8192 && env[3] == 1
        A, B, C = randn(rng, T, N, N), randn(rng, T, N, N), zeros(T, N, N)
        flops = 2.0 * N^3
        gc = !(T <: LinearAlgebra.BlasFloat)
        t0 = NaN
        if wanted("mul!")
            t0 = besttime(() -> mul!(C, A, B); gc)
            @printf("\n%s N = %d: mul! %.4f s, %.1f GFLOP/s\n", T, N, t0, flops / t0 / 1e9)
            println(io, join((env..., T, N, "mul!", 0, "", 0, t0, flops / t0 / 1e9, 1.0), ','))
            flush(io)
        end
        for (name, s) in SCHEMES, cse in csevalues()
            wanted(name) || continue
            # The control is only for generic types; by default skip it for BLAS types.
            METHODS === nothing && startswith(name, "classical") && T <: LinearAlgebra.BlasFloat &&
                continue
            heavy && (!cse || name == "Strassen") && continue
            seen = Set{Int}()
            for c in cutoffs(T, N)
                heavy && c ∉ (256, 512, 1024) && continue
                plan = plan_fastmul(s, T, N, N, N; cutoff = c, cse)
                d = length(plan.programs)
                (d == 0 || d in seen) && continue   # same plan as a smaller cut-off
                push!(seen, d)
                t = besttime(() -> fastmul!(C, A, B, plan); gc)
                @printf("  %-22s cse=%-5s cutoff %5d, %d level(s): %.4f s, %6.1f GFLOP/s, %.3f × mul!\n",
                        name, cse, c, d, t, flops / t / 1e9, t / t0)
                println(io, join((env..., T, N, "\"$name\"", c, cse, d, t, flops / t / 1e9,
                                  t / t0), ','))
                flush(io)
            end
        end
    end
    close(io)
end

run_study()
