# The ⟨4,4,4⟩:48 schemes with this package's own sharing of additions against PLinOpt's
# published programs: additions, workspace, error and time. Run with
#
#     julia --project=benchmark benchmark/published_programs.jl [--blas=1] [--sizes=4096,8192]
#           [--repeats=5] [--part=both|error|time]
#
# Time: Float64, default cut-off, one task, plans and output allocated beforehand. One
# variant at a time, to limit memory (about 6 GB for N = 8192). In every round own and
# published are timed next to each other, in alternating order, so a slow drift of the machine
# affects both. `gain` is the median over the rounds of own / published - 1 (positive: the
# published program is faster), with its range.
# Error: ‖Ĉ - AB‖_F / (‖A‖_F ‖B‖_F) in units of eps, median over the seeds, N = 512, at one
# to three levels, with a Float32 product against the Float64 one as reference.
using BilinearSchemes, LinearAlgebra, Printf, Random

median(x) = (s = sort(x); n = length(s); (s[(n+1)÷2] + s[n÷2+1]) / 2)

option(name, default) = (i = findlast(startswith("--$name="), ARGS); i === nothing ? default : split(ARGS[i], '='; limit = 2)[2])
const VARIANTS = (:rational, :accurate, :accurate_261)
const PART = option("part", "both")
PART in ("both", "error", "time") || error("--part must be both, error or time")
BLAS.set_num_threads(parse(Int, option("blas", "1")))
sizes = parse.(Int, split(option("sizes", "4096,8192"), ','))
repeats = parse(Int, option("repeats", "5"))

own(v) = dps48(v)
published(v) = dps48(v; program = :plinopt)

println("Julia $VERSION, $(Sys.cpu_info()[1].model), ",
        join((basename(l.libname) for l in BLAS.get_config().loaded_libs), ", "),
        ", $(BLAS.get_num_threads()) BLAS threads")

if PART != "time"
    println("\nvariant        program    adds  slots (A, B, C)   error, normal: 1, 2, 3 levels   uniform [0,1]: 1, 2, 3 levels")
    for v in VARIANTS, (label, s) in (("own", own(v)), ("published", published(v)))
        p = SchemeProgram(s, Float32)
        errs = map(((randn, 1), (randn, 2), (randn, 3), (rand, 1), (rand, 2), (rand, 3))) do (gen, levels)
            plan = plan_fastmul(s, Float32, 512, 512, 512; cutoff = 1, maxdepth = levels)
            median(map(1:20) do seed
                rng = Xoshiro(seed)
                A, B = gen(rng, Float32, 512, 512), gen(rng, Float32, 512, 512)
                C = Float64.(A) * Float64.(B)
                norm(fastmul(A, B, plan) - C) / (norm(A) * norm(B)) / eps(Float32)
            end)
        end
        @printf("%-14s %-10s %4d  %-16s", v, label, addition_count(p).total, p.nslots)
        foreach(e -> @printf(" %8.3f", e), errs)
        println()
    end
end

if PART != "error"
    println("\n    N  variant        levels  workspace own, publ. (× N²)   own s    publ. s    mul! s   gain (range)")
    for N in sizes
        rng = Xoshiro(N)
        A, B = rand(rng, N, N), rand(rng, N, N)
        C = zeros(N, N)
        for v in VARIANTS
            GC.gc()    # only one pair of plans in memory at a time
            ps = (plan_fastmul(own(v), A, B), plan_fastmul(published(v), A, B))
            bytes = 8 * (3N^2 + sum(workspace_length, ps))
            bytes < 0.6 * Sys.total_memory() || error("N = $N needs $(round(bytes / 2^30; digits = 1)) GiB, too much for this machine")
            foreach(p -> fastmul!(C, A, B, p), ps)    # compile and touch the workspace
            mul!(C, A, B)
            o, p, tmul = Float64[], Float64[], Float64[]
            for round in 1:repeats
                push!(tmul, @elapsed mul!(C, A, B))
                for k in (isodd(round) ? (1, 2) : (2, 1))
                    push!((o, p)[k], @elapsed fastmul!(C, A, B, ps[k]))
                end
            end
            g = 100 .* (o ./ p .- 1)
            @printf("%5d  %-14s %4d %14.3f %8.3f %14.3f %9.3f %9.3f   %+.1f%% (%+.1f to %+.1f)\n", N, v,
                    length(ps[1].programs), workspace_length(ps[1]) / N^2, workspace_length(ps[2]) / N^2,
                    median(o), median(p), median(tmul), median(g), extrema(g)...)
            flush(stdout)
            ps = nothing
        end
    end
end
