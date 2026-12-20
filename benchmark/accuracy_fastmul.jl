# Error study of fastmul! (v0.2 step 9). Results go in docs/src/accuracy.md.
#
#   julia -t auto --project=benchmark benchmark/accuracy_fastmul.jl [A] [B] [C] [D]
#
# With no arguments all four parts run (about 20 minutes on an Apple M1 with 4 threads).
#
# A. The v0.1 comparison (N = 256, Float64, BigFloat reference, three distributions, 10
#    seeds) with fastmul! instead of the reference evaluator, with and without sharing of
#    common subexpressions, which changes the order of the additions.
# B. Error against N at a fixed cut-off (64), so the number of levels grows with N, for
#    Float32 inputs against a Float64 reference. A Float64 product of Float32 matrices has
#    exact products and a summation error of about N ⋅ eps(Float64) relative, which for
#    N ≤ 8192 is below 1e-12, five orders of magnitude under eps(Float32).
# C. Error against the cut-off at N = 4096 (Float32, as B).
# D. Float64 check of B up to N = 1024 against a 128-bit BigFloat reference (threaded).
#
# Errors in units of eps(T): normwise ‖Ĉ − C‖_F / (‖A‖_F ‖B‖_F) and
# max-norm max|Ĉ − C| / (max|A| max|B|). BLAS runs single-threaded, so results do not depend
# on BLAS's threaded summation order.
using BilinearSchemes
using LinearAlgebra
using Printf
using Random

BLAS.set_num_threads(1)
const PARTS = isempty(ARGS) ? ["A", "B", "C", "D"] : ARGS

errs(Ĉ, C, A, B, T) = (norm(Ĉ - C) / (norm(A) * norm(B)) / eps(T),
                       maximum(abs, Ĉ - C) / (maximum(abs, A) * maximum(abs, B)) / eps(T))
mean(x) = sum(x) / length(x)
med(x) = (y = sort(x); isodd(length(y)) ? y[(end+1)÷2] : (y[end÷2] + y[end÷2+1]) / 2)
fmt(v) = @sprintf("%.3g / %.3g", med(v), maximum(v))

# BigFloat reference, columns in parallel: Float64 rounding of the product to `prec` bits.
function bigref(A::Matrix{Float64}, B::Matrix{Float64}; prec = 256)
    C = Matrix{Float64}(undef, size(A, 1), size(B, 2))
    setprecision(BigFloat, prec) do
        Ab = big.(A)
        Threads.@threads for j in axes(B, 2)
            C[:, j] .= Float64.(Ab * big.(B[:, j]))
        end
    end
    return C
end

const DISTS = ["uniform [0,1]" => (rng, T, n) -> rand(rng, T, n, n),
               "uniform [−1,1]" => (rng, T, n) -> 2 .* rand(rng, T, n, n) .- 1,
               "normal" => (rng, T, n) -> randn(rng, T, n, n)]

product(s, A, B; kw...) = fastmul(A, B, plan_fastmul(s, A, B; kw...))

# ---------------------------------------------------------------------------------------
if "A" in PARTS
    N = 256
    schemes = [(classical_scheme(2, 2, 2), 2), (strassen(), 2), (strassen_winograd(), 2),
               (dps48(:rational), 1), (dps48(:accurate), 1), (dps48(:accurate_261), 1)]
    res = Dict{Any,Vector{NTuple{2,Float64}}}()
    for (dname, gen) in DISTS, seed in 1:10
        rng = Xoshiro(seed)                      # the same matrices as benchmark/accuracy.jl
        A, B = gen(rng, Float64, N), gen(rng, Float64, N)
        C = bigref(A, B)
        push!(get!(res, (dname, "BLAS mul!", 0, true), NTuple{2,Float64}[]),
              errs(A * B, C, A, B, Float64))
        for (s, mult) in schemes, ℓ in 1:3, cse in (false, true)
            Ĉ = product(s, A, B; cutoff = 1, maxdepth = mult * ℓ, cse)
            push!(get!(res, (dname, s.name, ℓ, cse), NTuple{2,Float64}[]),
                  errs(Ĉ, C, A, B, Float64))
        end
    end
    for (metric, k) in (("normwise", 1), ("max-norm", 2))
        println("\n### A. ", metric, ", Float64, N = 256, fastmul! (median / max over 10 seeds, eps)\n")
        println("| Scheme | ℓ | sharing | ", join(first.(DISTS), " | "), " |")
        println("| :--- | ---: | :---: |", repeat(" ---: |", length(DISTS)))
        for name in ["BLAS mul!"; [s.name for (s, _) in schemes]], ℓ in 0:3, cse in (false, true)
            haskey(res, (first(DISTS[1]), name, ℓ, cse)) || continue
            cells = [fmt([e[k] for e in res[(d, name, ℓ, cse)]]) for (d, _) in DISTS]
            println("| ", name, " | ", ℓ, " | ", name == "BLAS mul!" ? "" : (cse ? "yes" : "no"),
                    " | ", join(cells, " | "), " |")
        end
    end
end

# ---------------------------------------------------------------------------------------
const GROWTH = [("Strassen–Winograd", strassen_winograd()), ("Strassen", strassen()),
                ("48 accurate_261", dps48(:accurate_261)), ("48 rational", dps48(:rational)),
                ("classical 2x2x2", classical_scheme(2, 2, 2))]

function growth_table(T, Ns, cutoff, seeds, ref)
    println("\n| scheme | ", join(("N = $N" for N in Ns), " | "), " |")
    println("| :--- |", repeat(" ---: |", length(Ns)))
    rows = Dict{String,Vector{String}}()
    data = Dict{Tuple{String,Int},Vector{NTuple{2,Float64}}}()
    lev = Dict{Tuple{String,Int},Int}()
    for N in Ns, (dname, gen) in DISTS[[1, 3]], seed in seeds
        rng = Xoshiro(1000N + seed)
        A, B = gen(rng, T, N), gen(rng, T, N)
        C = ref(A, B)
        push!(get!(data, ("BLAS mul! | $dname", N), NTuple{2,Float64}[]), errs(A * B, C, A, B, T))
        for (name, s) in GROWTH
            plan = plan_fastmul(s, A, B; cutoff)
            lev[(name, N)] = length(plan.programs)
            push!(get!(data, ("$name | $dname", N), NTuple{2,Float64}[]),
                  errs(fastmul(A, B, plan), C, A, B, T))
        end
    end
    for key in sort(unique(first.(keys(data))))
        name = strip(split(key, '|')[1])
        cells = [@sprintf("%.3g", med([e[1] for e in data[(key, N)]])) *
                 (haskey(lev, (name, N)) ? " ($(lev[(name, N)]))" : "") for N in Ns]
        println("| ", key, " | ", join(cells, " | "), " |")
    end
    return data, lev
end

if "B" in PARTS
    Ns = [256, 512, 1024, 2048, 4096, 8192]
    println("\n### B. normwise error against N, Float32, cut-off 64 (median over 3 seeds, eps(Float32); levels in brackets)")
    data, lev = growth_table(Float32, Ns, 64, 1:3, (A, B) -> Float64.(A) * Float64.(B))
    # Growth per level and fitted exponent, against error_bound_exponent.
    println("\nFitted growth (normal entries): error ∝ N^α over N = 512 … 8192, against log_k γ∞,2:\n")
    println("| scheme | α measured | per-level factor measured | γ∞,2 | log_k γ∞,2 |")
    println("| :--- | ---: | ---: | ---: | ---: |")
    for (name, s) in GROWTH
        xs = log.(Ns[2:end]); ys = log.([med([e[1] for e in data[("$name | normal", N)]]) for N in Ns[2:end]])
        α = sum((xs .- mean(xs)) .* (ys .- mean(ys))) / sum((xs .- mean(xs)) .^ 2)
        L = [lev[(name, N)] for N in Ns[2:end]]
        f = exp((ys[end] - ys[1]) / max(1, L[end] - L[1]))
        @printf("| %s | %.2f | %.2f | %.3g | %.3g |\n", name, α, f, growth_factor(s), error_bound_exponent(s))
    end
end

if "C" in PARTS
    N = 4096
    println("\n### C. normwise error against the cut-off, Float32, N = 4096, normal entries (median over 3 seeds, eps(Float32); levels in brackets)\n")
    cuts = [16, 32, 64, 128, 256, 512, 1024]
    println("| scheme | ", join(("cut-off $c" for c in cuts), " | "), " |")
    println("| :--- |", repeat(" ---: |", length(cuts)))
    mats = [(rng = Xoshiro(seed); (randn(rng, Float32, N, N), randn(rng, Float32, N, N))) for seed in 1:3]
    refs = [Float64.(A) * Float64.(B) for (A, B) in mats]
    for (name, s) in GROWTH
        cells = String[]
        for c in cuts
            plan = plan_fastmul(s, Float32, N, N, N; cutoff = c)
            e = [errs(fastmul(A, B, plan), C, A, B, Float32)[1] for ((A, B), C) in zip(mats, refs)]
            push!(cells, @sprintf("%.3g (%d)", med(e), length(plan.programs)))
        end
        println("| ", name, " | ", join(cells, " | "), " |")
    end
end

if "D" in PARTS
    println("\n### D. normwise error against N, Float64, cut-off 64, BigFloat (128-bit) reference (median over 2 seeds, eps(Float64); levels in brackets)")
    growth_table(Float64, [256, 512, 1024], 64, 1:2, (A, B) -> bigref(A, B; prec = 128))
end

println("\nJulia ", VERSION, ", ", Sys.CPU_NAME, ", ", Threads.nthreads(), " threads, BLAS: ",
        join(unique(basename(x.libname) for x in BLAS.get_config().loaded_libs), ", "))
