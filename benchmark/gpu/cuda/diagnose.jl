# Why does cuBLAS multiply N × N blocks faster inside fastmul! than on their own?
# (RTX 3080 Laptop, 2026-12-09/10: a standalone mul! at N = 2048–4096 in Float32/Float16 timed
# up to 4 times slower than seven such products inside one level of Strassen–Winograd, and
# varied by 4× between runs.) Interleaves, five rounds per case:
#   full     mul! on N × N CuArrays (leading dimension N)
#   view2N   mul! on N × N views into 2N × 2N arrays (leading dimension 2N, as in fastmul!)
#   padded   mul! on N × N views into (N+64) × N arrays (leading dimension not a power of 2)
#   fresh    full, with a newly allocated output each time
#   SW1      fastmul!, one level of Strassen–Winograd at size 2N, time / 7 (an upper bound
#            on one of its N × N products, since it includes the additions)
#
#   julia --project=benchmark/gpu/cuda benchmark/gpu/cuda/diagnose.jl
using CUDA, LinearAlgebra, Printf, BilinearSchemes

function t(f; reps = 20)
    f(); CUDA.synchronize()
    best = Inf
    for _ in 1:reps
        best = min(best, CUDA.@elapsed f())
    end
    return best
end

println(CUDA.name(CUDA.device()), ", CUDA.jl ", pkgversion(CUDA), ", math mode ", CUDA.math_mode())
for T in (Float32, Float16), N in (1024, 2048, 4096)
    A, B, C = CUDA.randn(T, N, N), CUDA.randn(T, N, N), CUDA.zeros(T, N, N)
    A2, B2, C2 = CUDA.randn(T, 2N, 2N), CUDA.randn(T, 2N, 2N), CUDA.zeros(T, 2N, 2N)
    Av, Bv, Cv = view(A2, 1:N, 1:N), view(B2, 1:N, 1:N), view(C2, 1:N, 1:N)
    Ap, Bp, Cp = CUDA.randn(T, N + 64, N), CUDA.randn(T, N + 64, N), CUDA.zeros(T, N + 64, N)
    Apv, Bpv, Cpv = view(Ap, 1:N, 1:N), view(Bp, 1:N, 1:N), view(Cp, 1:N, 1:N)
    plan = plan_fastmul(strassen_winograd(), A2, B2; cutoff = N)
    @assert length(plan.programs) == 1
    tf = 2.0 * N^3 / 1e12
    for round in 1:5
        r = (full = t(() -> mul!(C, A, B)),
             view2N = t(() -> mul!(Cv, Av, Bv)),
             padded = t(() -> mul!(Cpv, Apv, Bpv)),
             fresh = t(() -> A * B; reps = 5),
             SW1 = t(() -> fastmul!(C2, A2, B2, plan); reps = 5) / 7)
        @printf("%-7s N = %4d round %d, TFLOP/s per N×N product: %s\n", T, N, round,
                join((@sprintf("%s %.1f", k, tf / v) for (k, v) in pairs(r)), ", "))
    end
    A = B = C = A2 = B2 = C2 = Ap = Bp = Cp = plan = nothing; GC.gc(); CUDA.reclaim()
end
