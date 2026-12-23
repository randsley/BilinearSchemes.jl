# Does `suggest_scaling` choose well? Largest componentwise error, |Ĉ − C| / (|A| |B|), of fast
# products with each `scaling` setting, next to the estimates and the suggestion.
#
#   julia --project=benchmark benchmark/scaling_check.jl [N = 512] [seeds = 3]
#
# Float32, Float64 reference, cut-off 64, medians over the seeds, errors in eps(Float32).
# Prints the results and writes them to results/scaling-check-<cpu>-<N>.txt.
using BilinearSchemes, LinearAlgebra, Printf, Random

const N = isempty(ARGS) ? 512 : parse(Int, ARGS[1])
const SEEDS = 1:(length(ARGS) < 2 ? 3 : parse(Int, ARGS[2]))
const SC = (:none, :outside, :inside, :both)
const LINES = String[]
say(s) = (println(s); push!(LINES, s))
BLAS.set_num_threads(1)

logu(r, k, n) = 10 .^ (k .* (2 .* rand(r, n) .- 1))    # log-uniform in 10^±k
hilbert(n) = [1 / (i + j - 1) for i in 1:n, j in 1:n]
gauss(r, n) = randn(r, n, n)

const INPUTS = Any[
    ("normal", (r, n) -> (gauss(r, n), gauss(r, n))),
    ("uniform [0,1]", (r, n) -> (rand(r, n, n), rand(r, n, n)))]
for k in (0.5, 1, 2, 4)
    push!(INPUTS, ("rows, columns 10^±$k", (r, n) -> (logu(r, k, n) .* gauss(r, n), gauss(r, n) .* logu(r, k, n)')))
    push!(INPUTS, ("rows 10^±$k", (r, n) -> (logu(r, k, n) .* gauss(r, n), gauss(r, n))))
    push!(INPUTS, ("inner D, 1/D 10^±$k", (r, n) -> (d = logu(r, k, n); (gauss(r, n) .* d', gauss(r, n) ./ d))))
    push!(INPUTS, ("rows and inner 10^±$k", (r, n) -> (d = logu(r, k, n); (logu(r, k, n) .* gauss(r, n) .* d', gauss(r, n) ./ d))))
end
append!(INPUTS, Any[
    ("one row × 10^4", (r, n) -> (A = gauss(r, n); A[n ÷ 3, :] .*= 1e4; (A, gauss(r, n)))),
    ("one entry × 10^4", (r, n) -> (A = gauss(r, n); A[n ÷ 3, n ÷ 5] *= 1e4; (A, gauss(r, n)))),
    ("graded rows", (r, n) -> (10 .^ (-6 .* (0:n-1) ./ n) .* gauss(r, n), gauss(r, n))),
    ("rectangular, rows 10^±2", (r, n) -> (logu(r, 2, n ÷ 2) .* randn(r, n ÷ 2, n), randn(r, n, 3n ÷ 4))),
    ("lognormal σ=2", (r, n) -> (exp.(2 .* gauss(r, n)), exp.(2 .* gauss(r, n)))),
    ("sparse 10%", (r, n) -> (rand(r, n, n) .* (rand(r, n, n) .< 0.1), rand(r, n, n) .* (rand(r, n, n) .< 0.1))),
    ("Gaussian kernel", (r, n) -> (x = sort(rand(r, n)); K = [exp(-20 * (s - t)^2) for s in x, t in x]; (K, gauss(r, n)))),
    ("Hilbert × normal", (r, n) -> (hilbert(n), gauss(r, n))),
    ("Hilbert × Hilbert", (r, n) -> (hilbert(n), hilbert(n))),
    ("Cauchy × normal", (r, n) -> (x = rand(r, n); y = rand(r, n) .+ 1; ([1 / (s - t) for s in x, t in y], gauss(r, n)))),
    ("Vandermonde × normal", (r, n) -> (x = rand(r, n); ([s^(j - 1) for s in x, j in 1:n], gauss(r, n)))),
])

median(v) = sort(v)[(length(v) + 1) ÷ 2]

function run()
    say("Julia $VERSION, $(Sys.CPU_NAME), N = $N, seeds $SEEDS")
    say(@sprintf("%-24s %-9s| %-35s| %-35s| %-35s| %s", "input", "suggested", "estimates: none outside inside both",
                 "Strassen–Winograd, measured", "accurate_261, measured", "mul!"))
    for (name, gen) in INPUTS
        est, sw, ac = (zeros(length(SEEDS), 4) for _ in 1:3)
        bl, picks = zeros(length(SEEDS)), Symbol[]
        for (i, seed) in enumerate(SEEDS)
            A, B = map(X -> Float32.(X), gen(Xoshiro(1000N + seed), N))
            C, W = Float64.(A) * Float64.(B), abs.(Float64.(A)) * abs.(Float64.(B))
            cw(X) = maximum(((x, c, w),) -> w == 0 ? 0.0 : abs(x - c) / w, zip(X, C, W)) / eps(Float32)
            s = suggest_scaling(A, B)
            push!(picks, s.scaling)
            est[i, :] .= values(s.estimates)
            for (E, scheme) in ((sw, strassen_winograd()), (ac, dps48(:accurate_261)))
                plan = plan_fastmul(scheme, A, B; cutoff = 64)
                E[i, :] .= [cw(fastmul(A, B, plan; scaling)) for scaling in SC]
            end
            bl[i] = cw(A * B)
        end
        cells(E) = join((@sprintf("%8.2g", median(E[:, j])) for j in 1:4), ' ')
        say(@sprintf("%-24s %-9s| %s| %s| %s| %.2g", name, join(unique(picks), '/'), cells(est), cells(sw), cells(ac), median(bl)))
    end
    A, B, C = randn(Float32, N, N), randn(Float32, N, N), zeros(Float32, N, N)
    suggest_scaling(A, B)
    t = minimum(@elapsed(suggest_scaling(A, B)) for _ in 1:5)
    m = minimum(@elapsed(mul!(C, A, B)) for _ in 1:5)
    say(@sprintf("time of suggest_scaling: %.3g s, of mul! (one BLAS thread): %.3g s", t, m))
    write(joinpath(@__DIR__, "results", "scaling-check-$(Sys.CPU_NAME)-$N.txt"), join(LINES, "\n") * "\n")
end

run()
