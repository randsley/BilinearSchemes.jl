# Threaded block additions: fastmul! with the additions on 1 task against `threads` tasks
# (Julia threads), with the BLAS library's default number of threads for the products.
#
#   julia --project=benchmark -t <cores> benchmark/threads.jl [--mkl]
#
# Start Julia with as many threads as physical cores. Results: benchmark/results/
# threads-<cpu>.csv, and threads-<cpu>.txt with the bandwidth of the addition kernel alone.
"--mkl" in ARGS && using MKL
using BilinearSchemes, LinearAlgebra, Random, Printf
const F = BilinearSchemes

bt(f) = (f(); minimum(@elapsed(f()) for _ in 1:5))
nt = Threads.nthreads()
nt > 1 || error("start Julia with several threads, e.g. -t 8")
blas = basename(BLAS.get_config().loaded_libs[1].libname)
cpu = Sys.CPU_NAME
dir = joinpath(@__DIR__, "results")

# The addition kernel alone: dst = X11 − X22, blocks n × n.
open(joinpath(dir, "threads-$cpu.txt"), "w") do io
    println(io, "Julia $VERSION, $cpu, $nt Julia threads, $(BLAS.get_num_threads()) BLAS threads ($blas)")
    println(io, "Addition kernel dst = X11 - X22 alone, time with k tasks / time with 1 task:")
    for n in (512, 1024, 2048, 4096)
        X, dst, slots = rand(2n, 2n), zeros(n, n), [zeros(n, n)]
        ks = unique([1, 2, 4, nt])
        ts = [bt(() -> F._combine_threaded!(dst, X, 2, n, n, slots, [1, 4], [1.0, -1.0], k)) for k in ks]
        @printf(io, "  n = %4d: 1 task %.1f GB/s; %s\n", n, 3n^2 * 8 / ts[1] / 1e9,
                join(("$k tasks $(round(t / ts[1], digits = 2))" for (k, t) in zip(ks, ts)), ", "))
    end
end
print(read(joinpath(dir, "threads-$cpu.txt"), String))

path = joinpath(dir, "threads-$cpu.csv")
isfile(path) || write(path, "julia,blas,blas_threads,julia_threads,type,N,method,cutoff,levels,threads,time,mul_time,ratio\n")
rng = Xoshiro(1)
for T in (Float64, Float32), N in (2048, 4096, 8192)
    A, B, C = rand(rng, T, N, N), rand(rng, T, N, N), zeros(T, N, N)
    tm = bt(() -> mul!(C, A, B))
    for (name, s) in (("Strassen–Winograd", strassen_winograd()),
                      ("48 accurate_261 + SW", [dps48(:accurate_261), strassen_winograd()])),
            cutoff in (512, 1024, 2048), threads in (1, nt)
        p = plan_fastmul(s, A, B; cutoff, threads)
        isempty(p.programs) && continue
        t = bt(() -> fastmul!(C, A, B, p))
        line = join((VERSION, blas, BLAS.get_num_threads(), nt, T, N, "\"$name\"", cutoff,
                     length(p.programs), threads, t, tm, t / tm), ',')
        open(io -> println(io, line), path, "a")
        @printf("%s N=%d %-22s cutoff %4d levels %d threads %2d: %.2f\n", T, N, name, cutoff,
                length(p.programs), threads, t / tm)
    end
end
