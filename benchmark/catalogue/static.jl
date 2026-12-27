# Static properties, without any timing, of the catalogue files listed by `files.jl`:
#
#   julia --project=. -t 4 benchmark/catalogue/static.jl [output.tsv] [every]
#
# One line per file, written as soon as it is known, so an interrupted run continues where it
# stopped. `every` = k takes each k-th file only (a sample). Every scheme is verified exactly
# when it is read, and again when its program is compiled.
include("files.jl")
include("orient.jl")
using LinearAlgebra, Printf

const COLUMNS = ["n", "m", "p", "rank", "ring", "exponent", "kept", "streams", "traffic",
                 "adds_naive", "adds_ours", "ours_A", "ours_B", "ours_C", "adds_published",
                 "published_A", "published_B", "published_C", "slots_A", "slots_B", "slots_C",
                 "slots_published", "growth", "amp_C", "amp_A", "amp_B", "maxcoef", "nonunit", "hash",
                 "seconds", "path"]

function row(entry, reduced::Bool)
    t0 = time()
    x = reduced ? read_perminov_reduced(perminov_path(entry)) : perminov_scheme(entry; T = Rational{BigInt})
    s = reduced ? x.scheme : x
    (s.format, rank(s)) == (entry.format, entry.rank) ||
        error("$(entry.path): is $(s.format):$(rank(s)), index says $(entry.format):$(entry.rank)")
    n, m, p = s.format
    r = rank(s)
    ours = SchemeProgram(s, Float64)
    published = reduced ? SchemeProgram(x, Float64) : nothing
    ao = addition_count(ours)
    ap = reduced ? addition_count(published) : (total = "", A = "", B = "", C = "")
    coefs = Iterators.filter(!iszero, Iterators.flatten((s.U, s.V, s.W)))
    return [n, m, p, r, entry.ring, @sprintf("%.5f", 3log(r) / log(n * m * p)),
            @sprintf("%.5f", r / (n * m * p)), max(n * m, m * p, n * p) + r,
            @sprintf("%.3f", 3 + r * (1 / (n * m) + 1 / (m * p) + 1 / (n * p))),
            addition_count(s).total, ao.total, ao.A, ao.B, ao.C, ap.total, ap.A, ap.B, ap.C,
            ours.nslots...,
            reduced ? join(published.nslots, '+') : "",
            @sprintf("%.4f", growth_factor(s)), (@sprintf("%.4f", a) for a in amplifications(s))...,
            maximum(abs, coefs), count(c -> abs(c) != 1, coefs), ours.scheme_hash,
            @sprintf("%.2f", time() - t0), entry.path]
end

function main(out, every)
    jobs = [[(e, true) for e in reduced_entries()]; [(e, false) for e in lowest_rank_entries()]]
    jobs = jobs[1:every:end]
    seen = Set{String}()
    if isfile(out)
        head = collect(Iterators.take(eachline(out), 2))
        (length(head) == 2 && head[2] == join(COLUMNS, '\t')) ||
            error("$out does not start with this script's header; not adding to it")
        for l in Iterators.drop(eachline(out), 2)
            f = split(l, '\t')
            length(f) == length(COLUMNS) && push!(seen, String(last(f)))
        end
    else
        open(out, "w") do io
            println(io, "# Perminov's catalogue (MIT licence), commit ", perminov_commit(),
                    "; benchmark/catalogue/static.jl, BilinearSchemes ", pkgversion(BilinearSchemes))
            println(io, join(COLUMNS, '\t'))
        end
    end
    filter!(j -> !(j[1].path in seen), jobs)
    sort!(jobs; by = j -> j[1].bytes)
    println(length(seen), " done before, ", length(jobs), " to do"); flush(stdout)
    lk, next, failed, last_ = ReentrantLock(), Threads.Atomic{Int}(1), 0, time()
    @sync for _ in 1:Threads.nthreads()
        Threads.@spawn while true
            k = Threads.atomic_add!(next, 1)
            k > length(jobs) && break
            entry, reduced = jobs[k]
            line = try
                join(row(entry, reduced), '\t')
            catch err
                @lock lk begin
                    failed += 1
                    println("FAILED ", entry.path, ": ", first(sprint(showerror, err), 300)); flush(stdout)
                end
                continue
            end
            @lock lk begin
                open(io -> println(io, line), out, "a")
                if time() - last_ > 30
                    last_ = time()
                    println("  ", k, " of ", length(jobs)); flush(stdout)
                end
            end
        end
    end
    println(failed == 0 ? "complete" : "$failed files failed")
    return failed
end

out = length(ARGS) >= 1 ? ARGS[1] : joinpath(@__DIR__, "..", "results", "catalogue-static.tsv")
exit(main(out, length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 1) == 0 ? 0 : 1)
