# Accuracy study: normwise and max-norm error of each scheme against an accurate reference,
# per recursion level. Run with
#
#     julia --project=benchmark benchmark/accuracy.jl [extra_sms_prefix ...]
#
# Each extra argument is the prefix of a ⟨4,4,4⟩ L/R/P SMS triple to include as well.
#
# Comparison: all matrices are N × N with N = 256. Level ℓ means the matrix is split 4^ℓ ways
# in each dimension: ℓ recursion steps of a ⟨4,4,4⟩ scheme, or 2ℓ steps of a ⟨2,2,2⟩ scheme.
# The remaining blocks (N / 4^ℓ) are multiplied with BLAS `mul!`. ℓ = 0 is plain BLAS.
#
# Errors are reported in units of eps(T):
#   normwise  e_F   = ‖Ĉ − C‖_F / (‖A‖_F ‖B‖_F)
#   max-norm  e_max = max|Ĉ − C| / (max|A| ⋅ max|B|)
# C is the exact product to working accuracy: BigFloat (256-bit) for Float64 inputs,
# Float64 BLAS for Float32 inputs (products of Float32 values are exact in Float64, and the
# summation error, about N ⋅ eps(Float64), is far below eps(Float32)).
#
# Caveat: `evaluate` sums each linear combination naively in index order. Published error
# results for these schemes may assume a specific straight-line program; this measures the
# bilinear scheme itself under naive evaluation.

using BilinearSchemes
using LinearAlgebra
using Printf
using Random

const N = 256
const LEVELS = 0:3
const SEEDS = 1:10
const DISTS = [
    "uniform [0,1]"  => (rng, T, n) -> rand(rng, T, n, n),
    "uniform [−1,1]" => (rng, T, n) -> 2 .* rand(rng, T, n, n) .- 1,
    "normal"         => (rng, T, n) -> randn(rng, T, n, n),
]

schemes = Any[
    (classical_scheme(2, 2, 2), 2),
    (strassen(), 2),
    (strassen_winograd(), 2),
    (dps48(:rational), 1),
    (dps48(:accurate), 1),
    (dps48(:accurate_261), 1),
]
for prefix in ARGS
    push!(schemes, (read_sms(prefix, (4, 4, 4); name = "DPS 4x4x4:48 " *
                             replace(basename(prefix), "4x4x4_48_" => "")), 1))
end

reference(A::Matrix{Float64}, B) = setprecision(BigFloat, 256) do
    Float64.(big.(A) * big.(B))   # rounding the exact-to-256-bit product: error ≤ eps/2 relative
end
reference(A::Matrix{Float32}, B) = Float64.(A) * Float64.(B)

errors(Ĉ, C, A, B, T) = (norm(Ĉ - C) / (norm(A) * norm(B)) / eps(T),
                         maximum(abs, Ĉ - C) / (maximum(abs, A) * maximum(abs, B)) / eps(T))

# results[(T, dist, scheme name, ℓ)] = vector of (e_F, e_max) over seeds
results = Dict{Any,Vector{NTuple{2,Float64}}}()
for T in (Float64, Float32), (dname, gen) in DISTS, seed in SEEDS
    rng = Xoshiro(seed)
    A, B = gen(rng, T, N), gen(rng, T, N)
    C = reference(A, B)
    push!(get!(results, (T, dname, "BLAS mul!", 0), NTuple{2,Float64}[]),
          errors(A * B, C, A, B, T))
    for (s, mult) in schemes, ℓ in LEVELS
        ℓ == 0 && continue
        Ĉ = evaluate(s, A, B; depth = mult * ℓ)
        push!(get!(results, (T, dname, s.name, ℓ), NTuple{2,Float64}[]),
              errors(Ĉ, C, A, B, T))
    end
end

med(x) = (y = sort(x); isodd(length(y)) ? y[(end+1)÷2] : (y[end÷2] + y[end÷2+1]) / 2)
fmt(v) = @sprintf("%.3g / %.3g", med(v), maximum(v))

names = vcat("BLAS mul!", [s.name for (s, _) in schemes])
for (metric, k) in (("normwise e_F", 1), ("max-norm e_max", 2)), T in (Float64, Float32)
    println("\n### ", metric, ", ", T, ", N = ", N, " (median / max over ", length(SEEDS),
            " seeds, units of eps(", T, "))\n")
    println("| Scheme | ℓ | ", join(first.(DISTS), " | "), " |")
    println("| :--- | ---: |", repeat(" ---: |", length(DISTS)))
    for name in names, ℓ in LEVELS
        haskey(results, (T, first(DISTS[1]), name, ℓ)) || continue
        cells = [fmt([e[k] for e in results[(T, d, name, ℓ)]]) for (d, _) in DISTS]
        println("| ", name, " | ", ℓ, " | ", join(cells, " | "), " |")
    end
end
println("\nJulia ", VERSION, ", ", Sys.CPU_NAME, ", BLAS: ",
        join(unique(x.libname |> basename for x in BLAS.get_config().loaded_libs), ", "))
