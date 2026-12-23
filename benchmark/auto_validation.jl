# Validation of plan_fastmul(:auto, …) against a benchmark CSV (docs: Performance, Automatic
# selection). Usage:
#   julia --project=benchmark benchmark/auto_validation.jl [<cpu>.csv] [--threads=1]
#         [--blas=openblas|accelerate|mkl] [--repeats=1] [--extend=2048,4096] [--verbose]
# Compares, for each size, the candidate :auto predicts to be fastest (among those that were
# measured; mul! unless the predicted gain is at least 3%) with the fastest measured one. The model is measured now, on this machine, so run
# it on the machine of the CSV, with nothing else running. --repeats measures the model that
# many times, which shows how stable the choice is; --extend also times mul! at these larger
# sizes (those above the model's own) and shows the picks of a model that uses them; --verbose lists every candidate.
# Prints the results and writes them to results/auto-validation-<cpu>-<blas>-<threads>.txt.

using BilinearSchemes, LinearAlgebra, Printf
const OPTS = Dict(let kv = split(a[3:end], '='; limit = 2); kv[1] => get(kv, 2, "true") end
                  for a in ARGS if startswith(a, "--"))
issubset(keys(OPTS), ("threads", "blas", "repeats", "extend", "verbose")) || error("unknown option in $ARGS")
const LIB = get(OPTS, "blas", "openblas")
LIB in ("openblas", "accelerate", "mkl") || error("--blas is openblas, accelerate or mkl")
LIB == "accelerate" && @eval using AppleAccelerate
LIB == "mkl" && @eval using MKL
const THREADS = get(OPTS, "threads", "1")
BLAS.set_num_threads(parse(Int, THREADS))
const REPEATS = parse(Int, get(OPTS, "repeats", "1"))
const VERBOSE = haskey(OPTS, "verbose")
const EXTEND = haskey(OPTS, "extend") ? parse.(Int, split(OPTS["extend"], ',')) : Int[]
issorted(EXTEND) || error("--extend takes increasing sizes")
const OUT = joinpath(@__DIR__, "results", "auto-validation-$(Sys.CPU_NAME)-$LIB-$THREADS.txt")
const LINES = String[]
say(s...) = (println(s...); push!(LINES, string(s...)))

# The CSV is looked up in benchmark/results next to this script if the path given does not
# exist from the current folder, so the script runs from anywhere.
const CSV = let f = something(findfirst(a -> !startswith(a, "--"), ARGS), 0)
    f = f == 0 ? "apple-m1.csv" : ARGS[f]
    isfile(f) ? abspath(f) : joinpath(@__DIR__, "results", basename(f))
end
isfile(CSV) || error("no such file: $CSV (current folder: $(pwd()))")
say("Benchmark data: ", basename(CSV), "\nJulia ", VERSION, ", ", Sys.CPU_NAME, ", ", LIB, ", ", THREADS,
        " BLAS thread(s)")
const ROWS = [split(replace(l, "\"" => ""), ',') for l in readlines(CSV)[2:end]]
const NAMES = ("mul!", "Strassen–Winograd", "Strassen", "48 accurate_261", "48 accurate_261 + SW")

# The model with the rate of mul! at larger sizes added (fastest of three).
function extended(model, T)
    sizes = filter(>(last(model.sizes)), EXTEND)
    rates = map(sizes) do n
        A, B, C = ones(T, n, n), ones(T, n, n), zeros(T, n, n)
        2.0 * n^3 / minimum(@elapsed(mul!(C, A, B)) for _ in 1:3)
    end
    return CostModel([model.sizes; sizes], [model.rates; rates], model.addtime)
end

function validate(T, model, label)
    say("\n", T, ", ", label, ": mul! ", join(("$n: $(round(r / 1e9; digits = 0))" for (n, r) in
                                      zip(model.sizes, model.rates)), ", "),
            " GF/s; addition ", round(1e9 * model.addtime; digits = 2), " ns per element")
    R = [r for r in ROWS if r[3] == THREADS && occursin(LIB == "mkl" ? "mkl" : LIB, lowercase(r[2])) &&
         r[4] == string(T) && r[6] in NAMES && (r[6] == "mul!" || r[8] == "true")]
    isempty(R) && return say("  no such measurements in the file")
    for N in sort(unique(parse.(Int, getindex.(R, 5))))
        RN = [r for r in R if parse(Int, r[5]) == N]
        meas(m, l) = minimum((parse(Float64, r[10]) for r in RN if r[6] == m && parse(Int, r[9]) == l); init = Inf)
        best = minimum(parse(Float64, r[10]) for r in RN)
        c = filter(x -> isfinite(meas(x.method, x.levels)), fastmul_candidates(T, N, N, N; model))
        x = BilinearSchemes._autochoice(c)  # what :auto takes, among the measured candidates
        m = meas(x.method, x.levels)
        base = only(y.time for y in c if y.levels == 0)
        say(@sprintf("  N=%5d  pick %-20s ℓ=%d  measured/best %.3f  /mul! %.3f (predicted %.3f)  predicted/measured %.2f",
                N, x.method, x.levels, m / best, m / meas("mul!", 0), x.time / base, x.time / m))
        VERBOSE && for y in c
            say(@sprintf("      %-20s ℓ=%d  /mul! measured %.3f predicted %.3f", y.method, y.levels,
                    meas(y.method, y.levels) / meas("mul!", 0), y.time / base))
        end
    end
end

for _ in 1:REPEATS, T in (Float32, Float64)
    model = cost_model(T; refresh = true)   # measure now, not a model stored earlier
    validate(T, model, "model")
    isempty(EXTEND) || validate(T, extended(model, T), "extended model")
end
write(OUT, join(LINES, "\n") * "\n")
println("\nWritten to ", OUT)
