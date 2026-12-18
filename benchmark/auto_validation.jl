# Validation of plan_fastmul(:auto, …) against a benchmark CSV (docs: Performance, Automatic
# selection). Usage: julia --project=. benchmark/auto_validation.jl [<cpu>.csv]

using FastMatrixMultiplication, LinearAlgebra, Printf
BLAS.set_num_threads(1)
# The CSV is looked up in benchmark/results next to this script if the path given does not
# exist from the current folder, so the script runs from anywhere.
const CSV = let f = get(ARGS, 1, "apple-m1.csv")
    isfile(f) ? abspath(f) : joinpath(@__DIR__, "results", basename(f))
end
isfile(CSV) || error("no such file: $CSV (current folder: $(pwd()))")
println("Benchmark data: ", CSV, "\nJulia ", VERSION, ", ", Sys.CPU_NAME)
rows = [split(replace(l, "\"" => ""), ',') for l in readlines(CSV)[2:end]]
name = Dict("mul!" => "mul!", "Strassen–Winograd" => "Strassen–Winograd", "Strassen" => "Strassen",
            "48 accurate_261" => "48 accurate_261", "48 accurate_261 + SW" => "48 accurate_261 + SW")
for T in (Float32, Float64)
    cost_model(T; refresh = true)   # measure now, not a model stored earlier
    R = [r for r in rows if r[3] == "1" && r[4] == string(T) && haskey(name, r[6]) && (r[6] == "mul!" || r[8] == "true")]
    for N in sort(unique(parse.(Int, getindex.(R, 5))))
        RN = [r for r in R if parse(Int, r[5]) == N]
        meas(m, l) = minimum((parse(Float64, r[10]) for r in RN if r[6] == m && parse(Int, r[9]) == l); init = Inf)
        best = minimum(parse(Float64, r[10]) for r in RN)
        c = fastmul_candidates(T, N, N, N)
        # the fastest predicted candidate that was measured
        i = findfirst(x -> isfinite(meas(x.method, x.levels)), c)
        x = c[i]
        @printf("%s N=%5d  pick %-22s ℓ=%d  measured/best %.3f   predicted/measured %.2f\n", T, N, x.method, x.levels,
                meas(x.method, x.levels) / best, x.time / meas(x.method, x.levels))
    end
end
