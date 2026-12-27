# Predicted times of plans of up to three levels over every scheme of the static table, in all
# six orientations:
#
#   julia --project=. -t 4 benchmark/catalogue/search.jl M K N [blasthreads] [output.tsv]
#
# Time = additions · addtime + products · time of `mul!` on the leaf (the package's
# `cost_model`, measured on this machine), plus `mul!` on what peeling leaves over. Every
# scheme is tried on every level below the BEAM fastest partial plans of the level above.
# `amp` is the product of the levels' amplifications: a guide to the error, not a prediction.
include("orient.jl")
include("files.jl")
using LinearAlgebra, Printf

const TABLE = joinpath(@__DIR__, "..", "results", "catalogue-static.tsv")
const BEAM = 3000
const MINLEAF = 32

const BUILTIN = ["builtin:strassen" => strassen(), "builtin:winograd" => strassen_winograd(),
                 ("builtin:dps48-$v" => dps48(v; program = :plinopt)
                  for v in (:rational, :accurate, :accurate_261))...,
                 ("builtin:dps40-$(join(f, 'x'))" => plinopt336(f) for f in keys(PLINOPT_336))...]

struct Level
    format::NTuple{3,Int}
    rank::Int
    adds::NTuple{3,Int}
    amp::Float64
    path::String
    orientation::Int
    published::Bool
end
struct Partial
    levels::Vector{Int32}
    dims::NTuple{3,Int}
    calls::Float64
    above::Float64      # seconds spent above the leaves
    amp::Float64
    time::Float64       # with mul! on the leaves
end

function levels(; published)
    lines = readlines(TABLE)
    names = split(lines[2], '\t')
    col = Dict(n => i for (i, n) in enumerate(names))
    best = Dict{Tuple,Level}()
    for l in Iterators.drop(lines, 2)
        f = split(l, '\t')
        g(x) = f[col[x]]
        format, r = parse.(Int, (g("n"), g("m"), g("p"))), parse(Int, g("rank"))
        usepub = published && !isempty(g("adds_published")) &&
                 parse(Int, g("adds_published")) < parse(Int, g("adds_ours"))
        kind = usepub ? "published" : "ours"
        adds = parse.(Int, (g(kind * "_A"), g(kind * "_B"), g(kind * "_C")))
        amps = parse.(Float64, (g("amp_C"), g("amp_A"), g("amp_B")))
        for k in 0:5
            fo, ad = orient_counts(format, r, adds, k)
            lev = Level(fo, r, ad, amps[k%3+1], g("path"), k, usepub)
            # Same scheme (hash) and format: one of the equivalent orientations is enough.
            key = (g("hash"), fo, ad, lev.amp)
            haskey(best, key) || (best[key] = lev)
        end
    end
    # The package's own schemes and ⟨3,3,6⟩:40, which the catalogue lacks at these ranks.
    for (name, x) in BUILTIN
        s = x isa ReducedScheme ? x.scheme : x
        c = addition_count(SchemeProgram(x, Float64))
        for k in 0:5
            fo, ad = orient_counts(s.format, size(s.U, 2), (c.A, c.B, c.C), k)
            lev = Level(fo, size(s.U, 2), ad, amplifications(s)[k%3+1], name, k, x isa ReducedScheme)
            get!(best, (name, fo, ad, lev.amp), lev)
        end
    end
    return collect(values(best))
end

# Seconds of `mul!`, from the package's model.
leaf(model, (a, k, b)) = BilinearSchemes._multime(model, a, k, b)

function extend(p::Partial, i, l::Level, model)
    a, k, b = p.dims .÷ l.format
    min(a, k, b) >= MINLEAF || return nothing
    core = (a, k, b) .* l.format
    rest = prod(float.(p.dims)) - prod(float.(core))
    peel = rest == 0 ? 0.0 : 2rest / BilinearSchemes._rate(model, minimum(p.dims))
    above = p.above + p.calls * (peel + model.addtime *
            (l.adds[1] * float(a) * k + l.adds[2] * float(k) * b + l.adds[3] * float(a) * b))
    calls = p.calls * l.rank
    return Partial([p.levels; Int32(i)], (a, k, b), calls, above, p.amp * l.amp,
                   above + calls * leaf(model, (a, k, b)))
end

"All plans kept, fastest first; the first level is never pruned."
function search(dims, levs, model; depth = 3, beam = BEAM)
    root = Partial(Int32[], dims, 1.0, 0.0, 1.0, leaf(model, dims))
    all_, front = [root], [root]
    for d in 1:depth
        chunks = [Partial[] for _ in front]
        Threads.@threads :dynamic for q in eachindex(front)
            for (i, l) in enumerate(levs)
                x = extend(front[q], i, l, model)
                x === nothing || push!(chunks[q], x)
            end
            sort!(chunks[q]; by = x -> x.time)
            d > 1 && resize!(chunks[q], min(length(chunks[q]), 50))
        end
        front = sort!(reduce(vcat, chunks; init = Partial[]); by = x -> x.time)
        isempty(front) && break
        append!(all_, first(front, d == 1 ? length(front) : beam))
        resize!(front, min(length(front), beam))
    end
    return sort!(all_; by = x -> x.time)
end

describe(l::Level) = startswith(l.path, "builtin:") ? string(l.path[9:end], l.orientation == 0 ? "" : "#$(l.orientation)") : string("⟨", join(l.format, ","), "⟩:", l.rank, l.published ? "p" : "")

if abspath(PROGRAM_FILE) == @__FILE__
    dims = Tuple(parse.(Int, ARGS[1:3]))
    BLAS.set_num_threads(length(ARGS) >= 4 ? parse(Int, ARGS[4]) : 1)
    model = cost_model(Float64)
    levs = levels(published = true)
    plans = search(dims, levs, model)
    t0 = leaf(model, dims)
    println(dims, ", ", BLAS.get_num_threads(), " BLAS threads: ", length(levs), " oriented schemes; mul! ",
            round(t0; sigdigits = 3), " s; addtime ", round(model.addtime * 1e9; digits = 3), " ns")
    if length(ARGS) >= 5
        open(ARGS[5], "w") do io
            println(io, "speedup\tamp\tlevels\tpaths")
            for p in plans
                println(io, @sprintf("%.4f\t%.2f\t", t0 / p.time, p.amp), join((describe(levs[i]) for i in p.levels), " / "),
                        '\t', join((string(levs[i].path, "#", levs[i].orientation) for i in p.levels), ' '))
            end
        end
    end
    show_(p) = println(@sprintf("  %.3f× faster, amp %8.1f, ", t0 / p.time, p.amp), join((describe(levs[i]) for i in p.levels), " / "))
    println("fastest predicted:"); foreach(show_, first(plans, 10))
    for d in 1:3
        println("fastest of depth $d:"); foreach(show_, first(filter(p -> length(p.levels) == d, plans), 4))
    end
    println("time–amplification frontier:")
    a = Inf
    for p in plans
        p.amp < a || continue
        global a = p.amp
        show_(p)
    end
end
