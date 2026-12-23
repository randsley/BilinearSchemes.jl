# Accuracy on harder inputs (v0.4 plan, part A): badly scaled, log-uniform, structured and
# cancelling products, with normwise, componentwise and relative errors.
#
#   julia --project=benchmark benchmark/accuracy_inputs.jl [--sizes=512,2048] [--seeds=5] [--scaling=both]
#         [--cutoff=64] [--inputs=nonnegative] [--out=FILE]
#
# Float32 inputs, Float64 reference (products of Float32 values are exact in Float64; the
# reference's own summation error is far below eps(Float32) in all three measures). Errors in
# units of eps(Float32):
#   normwise       ‖Ĉ − C‖_F / (‖A‖_F ‖B‖_F)
#   componentwise  max_ij |Ĉ − C|_ij / (|A| |B|)_ij    (classical multiplication: ≤ about N)
#   relative       ‖Ĉ − C‖_F / ‖C‖_F
# `fastmul!` with cut-off 64 (as in the earlier study), one BLAS thread, sharing on and off.
# --inputs=nonnegative runs the nonnegative inputs instead (uniform, exponential, lognormal,
# sparse), for the error model of `:auto` (hardening plan, part 3); --cutoff changes the 64.
# Appends to benchmark/results/accuracy-inputs-<cpu>.csv (one row per seed); prints medians.
using BilinearSchemes
using LinearAlgebra
using Printf
using Random

opts = Dict(split(a[3:end], '=', limit = 2) for a in ARGS if startswith(a, "--") && occursin('=', a))
const SIZES = parse.(Int, split(get(opts, "sizes", "512,2048"), ','))
const SEEDS = 1:parse(Int, get(opts, "seeds", "5"))
const CUTOFF = parse(Int, get(opts, "cutoff", "64"))
const SET = get(opts, "inputs", "harder")
SET in ("harder", "nonnegative") || error("--inputs is harder or nonnegative")
const SCALING = Symbol(get(opts, "scaling", "none"))   # fastmul's scaling keyword, fast methods only
const OUT = get(opts, "out", joinpath(@__DIR__, "results",
                SET == "nonnegative" ? "accuracy-inputs-nonnegative-$(Sys.CPU_NAME).csv" :
                SCALING === :none ? "accuracy-inputs-$(Sys.CPU_NAME).csv" :
                                    "accuracy-inputs-scaling-$(SCALING)-$(Sys.CPU_NAME).csv"))
BLAS.set_num_threads(1)

logu(rng, k, dims...) = 10 .^ (k .* (2 .* rand(rng, dims...) .- 1))   # log-uniform in 10^±k

# Each input class gives (A, B) as Float64 matrices whose entries are Float32 values.
f32(X) = Float64.(Float32.(X))
const HARDER = [
    "normal" => (rng, n) -> (randn(rng, n, n), randn(rng, n, n)),
    "uniform [0,1]" => (rng, n) -> (rand(rng, n, n), rand(rng, n, n)),
    # D₁ X D₂ and D₃ Y D₄ with log-uniform diagonals: outside (D₁, D₄) and inside (D₂, D₃)
    # scaling at once.
    ("scaled 10^±$k" => (rng, n) -> (logu(rng, k, n) .* randn(rng, n, n) .* logu(rng, k, n)',
                                    logu(rng, k, n) .* randn(rng, n, n) .* logu(rng, k, n)')
     for k in (2, 4, 6))...,
    "log-uniform 10^±3" => (rng, n) -> (rand(rng, (-1, 1), n, n) .* logu(rng, 3, n, n),
                                        rand(rng, (-1, 1), n, n) .* logu(rng, 3, n, n)),
    "Hilbert × normal" => (rng, n) -> ([1 / (i + j - 1) for i in 1:n, j in 1:n], randn(rng, n, n)),
    "Cauchy × normal" => (rng, n) -> (let x = rand(rng, n), y = rand(rng, n) .+ 1
                                          [1 / (x[i] - y[j]) for i in 1:n, j in 1:n]
                                      end, randn(rng, n, n)),
    "Vandermonde × normal" => (rng, n) -> (let x = rand(rng, n)
                                               [x[i]^(j - 1) for i in 1:n, j in 1:n]
                                           end, randn(rng, n, n)),
    # [Y Y] · [X; E − X] = Y E: every entry of the product cancels to about 1e-3 of |A||B|.
    "cancelling" => (rng, n) -> (let Y = randn(rng, n, n ÷ 2), X = randn(rng, n ÷ 2, n)
                                     ([Y Y], [X; 1e-3 .* randn(rng, n ÷ 2, n) .- X])
                                 end),
]

# Nonnegative inputs, A and B alike. Sparse: that fraction of entries uniform on [0,1], the
# rest zero.
both(f) = (rng, n) -> (f(rng, n), f(rng, n))
const NONNEGATIVE = [
    "uniform [0,1]" => both((rng, n) -> rand(rng, n, n)),
    "exponential" => both((rng, n) -> randexp(rng, n, n)),
    "lognormal σ=1" => both((rng, n) -> exp.(randn(rng, n, n))),
    "lognormal σ=2" => both((rng, n) -> exp.(2 .* randn(rng, n, n))),
    "sparse 10%" => both((rng, n) -> rand(rng, n, n) .* (rand(rng, n, n) .< 0.1)),
    "sparse 1%" => both((rng, n) -> rand(rng, n, n) .* (rand(rng, n, n) .< 0.01)),
]
const INPUTS = SET == "nonnegative" ? NONNEGATIVE : HARDER

const METHODS = [
    ("BLAS mul!", nothing),
    ("classical 2x2x2 (control)", classical_scheme(2, 2, 2)),
    ("Strassen", strassen()),
    ("Strassen–Winograd", strassen_winograd()),
    ("48 rational", dps48(:rational)),
    ("48 accurate_261", dps48(:accurate_261)),
    ("48 accurate_261 + SW", [dps48(:accurate_261), strassen_winograd()]),
]

function errors(C32, C, absAB, nA, nB)
    E = Float64.(C32) .- C
    ε = Float64(eps(Float32))
    nw = norm(E) / (nA * nB) / ε
    cw = maximum(abs.(E) ./ max.(absAB, floatmin(Float64))) / ε
    rel = norm(E) / max(norm(C), floatmin(Float64)) / ε
    return nw, cw, rel
end

function run()
    mkpath(dirname(OUT))
    newfile = !isfile(OUT)
    io = open(OUT, "a")
    newfile && println(io, "julia,input,N,method,cse,levels,seed,normwise,componentwise,relative")
    results = Dict{Tuple,Vector{NTuple{3,Float64}}}()
    levels_of = Dict{Tuple,Int}()
    for N in SIZES, (iname, gen) in INPUTS, seed in SEEDS
        rng = Xoshiro(1000 * N + seed)
        A64, B64 = gen(rng, N)
        A64, B64 = f32(A64), f32(B64)
        A, B = Float32.(A64), Float32.(B64)
        C = A64 * B64
        absAB = abs.(A64) * abs.(B64)
        nA, nB = norm(A64), norm(B64)
        C32 = similar(A)
        for (mname, s) in METHODS, cse in (s === nothing ? (true,) : (true, false))
            if s === nothing
                mul!(C32, A, B); d = 0
            else
                plan = plan_fastmul(s, A, B; cutoff = CUTOFF, cse)
                fastmul!(C32, A, B, plan; scaling = SCALING); d = length(plan.programs)
            end
            e = errors(C32, C, absAB, nA, nB)
            key = (N, iname, mname, cse)
            push!(get!(results, key, NTuple{3,Float64}[]), e)
            levels_of[key] = d
            println(io, join((VERSION, "\"$iname\"", N, "\"$mname\"", cse, d, seed, e...), ','))
        end
        flush(io)
    end
    close(io)
    med(v) = (s = sort(v); n = length(s); isodd(n) ? s[(n+1)÷2] : (s[n÷2] + s[n÷2+1]) / 2)
    for N in SIZES, (iname, _) in INPUTS
        @printf("\nN = %d, %s (median over %d seeds; normwise / componentwise / relative, eps(Float32))\n",
                N, iname, length(SEEDS))
        for (mname, s) in METHODS, cse in (s === nothing ? (true,) : (true, false))
            key = (N, iname, mname, cse)
            v = results[key]
            @printf("  %-28s %-6s ℓ=%d  %10.3g %10.3g %10.3g\n", mname, s === nothing ? "" : (cse ? "cse" : "no cse"),
                    levels_of[key], med(first.(v)), med(getindex.(v, 2)), med(last.(v)))
        end
    end
end

run()
