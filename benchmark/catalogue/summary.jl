# The frontier of each problem in files written by `measure.jl` (or `run.jl`):
#
#   julia benchmark/catalogue/summary.jl file.txt...
#
# A plan is dropped if another is at least as good in time, both errors and workspace and
# better in one, where time differences under 3% and error or workspace differences under 5%
# count as ties. A plan measured in several blocks keeps the median speed-up, leaving out the
# blocks where its rounds ranged over more than 25 points if a steadier one exists.
#
#   julia benchmark/catalogue/summary.jl --shortlist file.txt...
#
# prints the frontier plans that are not the package's own and at least as fast as `mul!`, for
# timing on another machine (`shortlist.tsv`).
using Printf
median(x) = (s = sort(x); n = length(s); (s[(n+1)÷2] + s[n÷2+1]) / 2)
struct Plan; name::String; speeds::Vector{NTuple{2,Float64}}; err::NTuple{2,Float64}; work::Float64; own::Bool; ids::String; end
speed(p) = (ok = [s for (s, r) in p.speeds if r <= 25]; median(isempty(ok) ? first.(p.speeds) : ok))

function blocks(files)
    out, order = Dict{String,Dict{String,Plan}}(), String[]
    cur = nothing
    for file in files, l in eachline(file)
        m = match(r"^Julia .*, (.+), (\d+) BLAS threads, (\(.*?\))", l)
        if m !== nothing
            k = "$(m[1]), $(m[3]), $(m[2]) threads"
            haskey(out, k) || (push!(order, k); out[k] = Dict{String,Plan}())
            cur = out[k]
            continue
        end
        f = split(l, '\t')
        (length(f) >= 10 && f[1] != "why") || continue
        # Plans are the same only if their files and orientations are.
        id = length(f) >= 11 && !isempty(f[11]) ? f[11] : f[10]
        p = get!(cur, id) do
            Plan(f[10], NTuple{2,Float64}[], (parse(Float64, f[6]), parse(Float64, f[7])), parse(Float64, f[8]), f[1] == "own", id)
        end
        r = parse.(Float64, split(f[5], ".."; keepempty = false))
        push!(p.speeds, (parse(Float64, f[3]), isempty(r) ? 0.0 : r[2] - r[1]))
    end
    return order, out
end

function dominates(q, p)
    a = (1 / speed(q), q.err..., q.work)
    b = (1 / speed(p), p.err..., p.work)
    tol = (1.03, 1.05, 1.05, 1.05)
    return all(a .<= b .* tol) && any(a .* tol .< b)
end

const SHORT = "--shortlist" in ARGS
order, out = blocks(filter(!=("--shortlist"), ARGS))
for k in order
    plans = sort!(collect(values(out[k])); by = p -> -speed(p))
    SHORT || println("\n", k, ": ", length(plans), " plans")
    for p in plans
        any(q -> q !== p && dominates(q, p), plans) && continue
        if SHORT
            m = match(r"\((\d+), (\d+), (\d+)\), (\d+) threads", k)
            p.own || speed(p) < 1 || println(join(m.captures[1:3], 'x'), '\t', m[4] == "1" ? "single" : "multi", '\t', p.name, '\t', p.ids)
            continue
        end
        @printf("  %.3f  err %.3f / %.3f  work %.2f  %s%s%s\n", speed(p), p.err..., p.work, p.name,
                p.own ? "  [own]" : "", length(p.speeds) > 1 ? "  (runs: " * join(first.(p.speeds), ", ") * ")" : "")
    end
end
