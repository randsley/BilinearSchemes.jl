# Benchmark suite for BilinearSchemes (BenchmarkTools `SUITE` convention), for
# tracking regressions. The performance study that the docs report is performance.jl.
using BenchmarkTools
using BilinearSchemes
using LinearAlgebra
using Random

const SUITE = BenchmarkGroup()

let rng = Xoshiro(1)
    for N in (512, 1024)
        A, B, C = rand(rng, N, N), rand(rng, N, N), zeros(N, N)
        g = SUITE["Float64 N=$N"] = BenchmarkGroup()
        g["mul!"] = @benchmarkable mul!($C, $A, $B)
        for (name, s) in (("Strassen–Winograd", strassen_winograd()),
                          ("48 accurate_261", dps48(:accurate_261)))
            plan = plan_fastmul(s, A, B; cutoff = 128)
            g[name] = @benchmarkable fastmul!($C, $A, $B, $plan)
        end
    end
    # A generic element type, where the leaf is not BLAS.
    A, B, C = rand(rng, BigFloat, 64, 64), rand(rng, BigFloat, 64, 64), zeros(BigFloat, 64, 64)
    g = SUITE["BigFloat N=64"] = BenchmarkGroup()
    g["mul!"] = @benchmarkable mul!($C, $A, $B)
    g["Strassen–Winograd"] = @benchmarkable fastmul!($C, $A, $B,
                                                     $(plan_fastmul(strassen_winograd(), A, B; cutoff = 8)))
end
