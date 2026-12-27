# The study on one machine: for each problem, predictions with this machine's own cost model
# (`search.jl`), then timings (`measure.jl`), one problem at a time.
#
#   julia --project=. benchmark/catalogue/run.jl blasthreads output.txt [MxKxN...]
#   julia --project=. benchmark/catalogue/run.jl blasthreads output.txt --recheck [MxKxN...]
#
# The second form times only the package's own plans, up to four levels deep, and the best
# catalogue plans of the first runs on both machines (`recheck.tsv`).
# Only the scheme files that are timed are downloaded. A problem already in the output is
# skipped, so an interrupted run can be started again.
const THREADS, OUT = ARGS[1], ARGS[2]
const RECHECK = "--recheck" in ARGS
const GIVEN = filter(!=("--recheck"), ARGS[3:end])
const PROBLEMS = !isempty(GIVEN) ? GIVEN : ["4608x4608x4608", "8192x1024x8192", "8192x8192x1024", "8192x8192x8192"]
script(name) = joinpath(@__DIR__, name)
julia(args...) = `$(Base.julia_cmd()) --project=$(Base.active_project()) $args`

mkpath(dirname(abspath(OUT)))
for (i, problem) in enumerate(PROBLEMS)
    dims = split(problem, 'x')
    header = "$THREADS BLAS threads, ($(join(dims, ", ")))"
    if isfile(OUT) && occursin(header, read(OUT, String))
        println("$problem: already done"); continue
    end
    println("$problem ($i of $(length(PROBLEMS)))"); flush(stdout)
    mktempdir() do dir
        tsv, txt = RECHECK ? "-" : joinpath(dir, "predictions.tsv"), joinpath(dir, "times.txt")
        RECHECK || run(pipeline(julia("-t", "4", script("search.jl"), dims..., THREADS, tsv); stdout = devnull))
        println("$problem: timing"); flush(stdout)
        t = @elapsed run(pipeline(julia(script("measure.jl"), dims..., THREADS, tsv,
              RECHECK && prod(parse.(Int, dims)) < 8192^3 ? "5" : "3", "3", script(RECHECK ? "recheck.tsv" : "shortlist.tsv"), "4", "2"); stdout = txt))
        text = read(txt, String)
        open(io -> println(io, text), OUT, "a")
        println("$problem: done in $(round(Int, t / 60)) min, ", count("FAILED", text), " failed, ",
                count("skipped", text), " skipped"); flush(stdout)
    end
end
