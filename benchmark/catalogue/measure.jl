# Time, error and workspace of plans chosen from the predictions of `search.jl`:
#
#   julia --project=. benchmark/catalogue/measure.jl M K N blasthreads predictions.tsv [rounds] [nfast] [shortlist.tsv] [nfrontier] [nslow]
#
# Chosen: the package's own plans, the predicted time–amplification frontier, the `nfast`
# fastest different format sequences, and 4 plans at random among those predicted over 15%
# slower than the best, to test the prediction; and the plans of a shortlist, by default none
# (`nfrontier` and `nslow` limit the second and the last group). With `-` for the predictions,
# only the package's own plans and the shortlist. Every plan is timed next to one fixed
# reference plan, in alternating order, so a drift of the machine affects both.
# Error: ‖Ĉ - AB‖_F / (‖A‖_F ‖B‖_F) in units of eps, Float32 against Float64, on the problem
# reduced so that its longest side is 1024, with the same levels; median of 5 seeds.
include("orient.jl")
include("files.jl")
using LinearAlgebra, Printf, Random

const DIMS = Tuple(parse.(Int, ARGS[1:3]))
BLAS.set_num_threads(parse(Int, ARGS[4]))
const ROUNDS = length(ARGS) >= 6 ? parse(Int, ARGS[6]) : 3
const NFAST = length(ARGS) >= 7 ? parse(Int, ARGS[7]) : 10
const SHORTLIST = length(ARGS) >= 8 ? ARGS[8] : ""
const NFRONTIER = length(ARGS) >= 9 ? parse(Int, ARGS[9]) : typemax(Int)
const NSLOW = length(ARGS) >= 10 ? parse(Int, ARGS[10]) : 4
median(x) = (s = sort(x); n = length(s); (s[(n+1)÷2] + s[n÷2+1]) / 2)

const ENTRIES = Dict(e.path => (e, red) for (es, red) in ((reduced_entries(), true), (lowest_rank_entries(), false)) for e in es)
const CACHE = Dict{String,Any}()
function level(id)
    get!(CACHE, id) do
        path, k = split(id, '#')
        x = if startswith(path, "builtin:")
            path == "builtin:strassen" ? strassen() : path == "builtin:winograd" ? strassen_winograd() :
                occursin("dps40-", path) ? plinopt336(Tuple(parse.(Int, split(split(path, "dps40-")[2], 'x')))) :
                dps48(Symbol(split(path, "dps48-")[2]); program = :plinopt)
        else
            e, red = ENTRIES[path]
            red ? read_perminov_reduced(perminov_path(e)) : perminov_scheme(e)
        end
        # The published program only where it was predicted with it (fewer additions).
        orient_at(x, parse(Int, k))
    end
end

struct Pick; why::String; speedup::Float64; amp::Float64; name::String; ids::Vector{String}; end
function picks(file)
    rows = map(file == "-" ? String[] : collect(Iterators.drop(eachline(file), 1))) do l
        f = split(l, '\t')
        Pick("", parse(Float64, f[1]), parse(Float64, f[2]), f[3], split(f[4]))
    end
    filter!(r -> !isempty(r.ids), rows)
    out, seen = Pick[], Set{String}()
    # One plan per set of formats up to transposition of the whole product.
    key(r) = r.name
    add(r, why) = key(r) in seen || (push!(seen, key(r)); push!(out, Pick(why, r.speedup, r.amp, r.name, r.ids)))
    W, D = "builtin:winograd#0", "builtin:dps48-accurate_261#0"
    for ids in ([W], [W, W], [W, W, W], [W, W, W, W], [D], [D, W], [D, W, W])
        i = findfirst(r -> r.ids == ids, rows)
        name = join(map(x -> x[9:end-2], ids), " / ")
        add(Pick("", i === nothing ? NaN : rows[i].speedup, i === nothing ? NaN : rows[i].amp, name, ids), "own")
    end
    if !isempty(SHORTLIST)
        for l in eachline(SHORTLIST)
            f = split(l, '\t')
            f[1] == join(DIMS, 'x') && (f[2] == "single") == (ARGS[4] == "1") || continue
            ids = split(f[4])
            i = findfirst(r -> r.ids == ids, rows)
            add(Pick("", i === nothing ? NaN : rows[i].speedup, i === nothing ? NaN : rows[i].amp, f[3], ids), "shortlist")
        end
    end
    isempty(rows) && return out
    best, a, nf = rows[1].speedup, Inf, 0
    for r in rows
        nf < NFRONTIER || break
        r.speedup >= best / 1.15 && r.amp < 0.9a || continue
        a = r.amp
        key(r) in seen || (add(r, "frontier"); nf += 1)
    end
    n = 0
    for r in rows
        n < NFAST || break
        key(r) in seen || (add(r, "fast"); n += 1)
    end
    slow = filter(r -> r.speedup < best / 1.15, rows)
    isempty(slow) || foreach(r -> add(r, "slow"), rand(Xoshiro(1), slow, NSLOW))
    return out
end

function errors(schemes)
    M, K, N = small = DIMS .* 1024 .÷ maximum(DIMS)
    plan = isempty(schemes) ? nothing : plan_fastmul(schemes, Float32, small...; cutoff = 1, maxdepth = length(schemes))
    return map((randn, rand)) do gen
        median(map(1:5) do seed
            rng = Xoshiro(seed)
            A, B = gen(rng, Float32, M, K), gen(rng, Float32, K, N)
            C = Float64.(A) * Float64.(B)
            norm((plan === nothing ? A * B : fastmul(A, B, plan)) - C) / (norm(A) * norm(B)) / eps(Float32)
        end)
    end
end

function main(chosen)
    M, K, N = DIMS
    rng = Xoshiro(1)
    A, B, C = rand(rng, M, K), rand(rng, K, N), zeros(M, N)
    mkplan(ids) = plan_fastmul([level(i) for i in ids], A, B; cutoff = 1, maxdepth = length(ids))
    refids = chosen[findfirst(p -> p.why == "own" && length(p.ids) == 1 && occursin("dps48", p.ids[1]), chosen)].ids
    ref = mkplan(refids)
    fastmul!(C, A, B, ref); mul!(C, A, B)
    tm = [@elapsed(mul!(C, A, B)) for _ in 1:ROUNDS]
    tr = [@elapsed(fastmul!(C, A, B, ref)) for _ in 1:ROUNDS]
    size_ = M * K + K * N + M * N
    println("Julia $VERSION, $(Sys.cpu_info()[1].model), ", BLAS.get_num_threads(), " BLAS threads, ",
            DIMS, ", $ROUNDS rounds; reference: dps48 accurate_261, one level")
    @printf("mul! %.3f s (spread %.1f%%), reference %.3f s\n", median(tm), 100 * (maximum(tm) / minimum(tm) - 1), median(tr))
    println("why\tpredicted\tmeasured\tvs_ref_%\trange_%\terr_normal\terr_uniform\tworkspace\tamp\tplan\tids")
    e = errors([])
    @printf("own\t1.000\t1.000\t%.1f\t\t%.3f\t%.3f\t0\t1\tmul!\t\n", 100 * (median(tr) / median(tm) - 1), e...)
    base = median(tm) / median(tr)
    for p in chosen
        try
            plan = mkplan(p.ids)
            bytes = 8 * (size_ + workspace_length(plan) + workspace_length(ref))
            bytes < 0.6 * Sys.total_memory() || (println("skipped, too much memory: ", p.name); continue)
            fastmul!(C, A, B, plan)
            t, r = Float64[], Float64[]
            for i in 1:ROUNDS, k in (isodd(i) ? (1, 2) : (2, 1))
                k == 1 ? push!(t, @elapsed fastmul!(C, A, B, plan)) : push!(r, @elapsed fastmul!(C, A, B, ref))
            end
            g = 100 .* (r ./ t .- 1)
            @printf("%s\t%.3f\t%.3f\t%+.1f\t%+.1f..%+.1f\t%.3f\t%.3f\t%.2f\t%.1f\t%s\t%s\n", p.why, p.speedup,
                    base * (1 + median(g) / 100), median(g), extrema(g)..., errors([level(i) for i in p.ids])...,
                    workspace_length(plan) / size_, p.amp, p.name, join(p.ids, ' '))
        catch err
            println("FAILED ", p.name, ": ", first(sprint(showerror, err), 200))
        end
        flush(stdout)
    end
end
main(picks(ARGS[5]))
