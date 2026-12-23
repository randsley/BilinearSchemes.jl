# What `:auto` predicts for a product on this machine, and the code to use.
#   julia --project=DIR advise.jl --size=N|M,K,N [--type=Float64] [--blas-threads=1]
#         [--inputs=general|normal|nonnegative] [--maxerror=E] [--memory-gb=G] [--top=8]
# CPU arrays only. Nothing is multiplied at the requested size; the first run measures the
# machine (a few seconds with several BLAS threads) and stores the result.

include(joinpath(@__DIR__, "common.jl"))

function main(args; io = stdout)
    o = options(args, ["size", "type", "blas-threads", "inputs", "maxerror", "memory-gb", "top"])
    haskey(o, "size") || error("--size is required")
    M, K, N = sizes(o["size"])
    T = elementtype(get(o, "type", "Float64"))
    haskey(o, "blas-threads") && BLAS.set_num_threads(parse(Int, o["blas-threads"]))
    inputs = Symbol(get(o, "inputs", "general"))
    maxerror = haskey(o, "maxerror") ? parse(Float64, o["maxerror"]) : nothing
    memory = memorylimit(o, T)

    c = fastmul_candidates(T, M, K, N; inputs, maxerror, memory)
    t0 = only(x.time for x in c if x.levels == 0)
    # The package's own rule (from v0.4.2: mul! unless the predicted gain is at least 3%).
    best = isdefined(BilinearSchemes, :_autochoice) ? BilinearSchemes._autochoice(c) :
           c[findfirst(x -> x.feasible, c)]
    machine(io)
    println(io, "Product: $M × $K times $K × $N, $T, inputs = :$inputs")
    println(io, "\nPREDICTIONS, not measurements (time from a model of this machine; error normwise, in")
    println(io, "units of eps($T), within a factor of about 2 of the measured medians, not a bound):\n")
    @printf(io, "%-24s %6s %12s %8s %8s %14s %s\n", "method", "levels", "time (s)", "/ mul!",
            "error", "workspace (GB)", "within limits")
    shown = c[1:min(end, parse(Int, get(o, "top", "8")))]
    for x in unique([shown; best; c[findfirst(x -> x.levels == 0, c)]])
        @printf(io, "%-24s %6d %12.4g %8.2f %8.2g %14.3g %s%s\n", x.method, x.levels, x.time,
                x.time / t0, x.error, x.workspace * bytes(T) / 1e9, x.feasible ? "yes" : "no",
                x === best ? "   <- chosen" : "")
    end

    kw = string(inputs === :general ? "" : ", inputs = :$inputs",
                maxerror === nothing ? "" : ", maxerror = $maxerror",
                memory === nothing ? "" : ", memory = $memory")
    println(io, "\nCode:")
    if best.levels == 0
        println(io, "    C = A * B        # plain mul! is predicted to be the best choice within the limits")
    else
        println(io, "    C = fastmul(A, B; scheme = :auto$kw)")
        println(io, "    # several products of this size: build the plan once")
        println(io, "    plan = plan_fastmul(:auto, A, B$kw); fastmul!(C, A, B, plan)")
    end
    println(io, "\nNotes:")
    best.levels > 0 && best.time > 0.95t0 &&
        println(io, "- The predicted gain is under 5%: treat it as a tie and measure, or use mul!.")
    T <: LinearAlgebra.BlasFloat && BLAS.get_num_threads() > 1 &&
        println(io, "- with several BLAS threads :auto has been validated on two machines only, less closely than with one: confirm with measure.jl.")
    T <: LinearAlgebra.BlasFloat ||
        println(io, "- :auto has been validated only for Float32 and Float64: measure before relying on this.")
    maxerror !== nothing && maxerror < c[findfirst(x -> x.levels == 0, c)].error &&
        println(io, "- The error limit is below the predicted error of mul! itself.")
    println(io, "- Badly scaled rows or columns are not detected. If small entries of the product matter, ",
            isdefined(BilinearSchemes, :suggest_scaling) ? "run suggest_scaling(A, B) on them." :
            "use mul!, or scaling = :both.")
    return best
end

abspath(PROGRAM_FILE) == @__FILE__() && main(ARGS)
