# Performance of fastmul on AbstractAlgebra/Nemo matrices (the package extension), against
# the ring's own product and AbstractAlgebra's generic Strassen.
#
#   julia --project=benchmark benchmark/rings.jl [--rings=a,b] [--out=path.csv]
#   julia --project=benchmark benchmark/rings.jl --report[=path.csv]     # tables for the docs
#
# Ring elements are Julia objects that allocate, so (as for BigFloat, see bigfloat.jl) the
# timings depend on the state of the heap: every case runs in a fresh process, with
# GC.gc() before every run. Each process times the ring's own product too, and the ratio is
# taken within the process. Results: benchmark/results/rings-<cpu>.csv.
using Printf
# Only the worker processes load Nemo (at top level, so that the worker's code is compiled
# after it is loaded).
if !isempty(ARGS) && ARGS[1] == "--worker"
    using Nemo, BilinearSchemes, Random
end

const RESULTS = joinpath(@__DIR__, "results")

# name => (sizes, cut-offs, rational schemes allowed)
const RINGS = [
    "QQ(2^(1/3))" => ((64, 128, 256), (16, 32), true),     # number field, degree 3
    "QQ(2^(1/8))" => ((64, 128), (16, 32), true),          # number field, degree 8
    "ZZ[y] deg 8" => ((64, 128), (16, 32), false),         # polynomials of degree 8
    "GF(p) generic" => ((128, 256, 512), (16, 32, 64), true),  # AbstractAlgebra.GF, p = 2^31 - 1
    "ZZ FLINT" => ((256, 512, 1024), (64, 128, 256), false),   # Nemo ZZMatrix, entries in -9:9
    "GF(p) FLINT" => ((256, 512, 1024), (64, 128, 256), true), # Nemo fpMatrix, p = 2^31 - 1
]

const METHODS = ["AbstractAlgebra Strassen", "Strassen–Winograd", "Strassen–Winograd, no CSE",
                 "Strassen", "48 accurate_261 + SW", "classical 2x2x2 (control)"]

function worker(ring, N, method, cutoff)
    AA = Nemo.AbstractAlgebra
    Random.seed!(1)
    x = nothing
    if ring == "QQ(2^(1/3))" || ring == "QQ(2^(1/8))"
        Qx, x = Nemo.QQ["x"]
        d = ring == "QQ(2^(1/3))" ? 3 : 8
        R, a = Nemo.number_field(x^d - 2, "a")
        rnd = () -> sum(rand(-9:9) * a^i for i in 0:d-1)
    elseif ring == "ZZ[y] deg 8"
        R, y = Nemo.polynomial_ring(Nemo.ZZ, "y")
        rnd = () -> R(rand(-9:9, 9))
    elseif ring == "GF(p) generic"
        R = AA.GF(2^31 - 1)
        rnd = () -> R(rand(0:2^31-2))
    elseif ring == "ZZ FLINT"
        R = Nemo.ZZ
        rnd = () -> R(rand(-9:9))
    else
        R = Nemo.Native.GF(2^31 - 1)
        rnd = () -> R(rand(0:2^31-2))
    end
    A = AA.matrix(R, [rnd() for _ in 1:N, _ in 1:N])
    B = AA.matrix(R, [rnd() for _ in 1:N, _ in 1:N])
    C = AA.zero_matrix(R, N, N)
    Cref = AA.zero_matrix(R, N, N)
    classical! = () -> AA.mul!(Cref, A, B)
    levels = 0
    local run!
    if method == "AbstractAlgebra Strassen"
        run! = () -> AA.Strassen.mul!(C, A, B; cutoff)
        n = N
        while n > cutoff
            n ÷= 2
            levels += 1
        end
    else
        scheme = method == "Strassen–Winograd" ? strassen_winograd() :
                 method == "Strassen–Winograd, no CSE" ? strassen_winograd() :
                 method == "Strassen" ? strassen() :
                 method == "48 accurate_261 + SW" ? [dps48(:accurate_261), strassen_winograd()] :
                 classical_scheme(2, 2, 2)
        plan = plan_fastmul(scheme, A, B; cutoff, cse = method != "Strassen–Winograd, no CSE")
        levels = length(plan.programs)
        run! = () -> fastmul!(C, A, B, plan)
    end
    classical!()
    run!()
    C == Cref || error("$method on $ring, N = $N: wrong product")
    # Alternate the two, GC before each run; minimum of each. Fewer runs for slow cases.
    t0 = @elapsed classical!()
    runs = t0 > 5 ? 2 : 3
    tc, tm = t0, Inf
    for _ in 1:runs
        GC.gc()
        tm = min(tm, @elapsed run!())
        GC.gc()
        tc = min(tc, @elapsed classical!())
    end
    return levels, tm, tc
end

# Markdown tables for the docs from a results CSV. Each time is divided by the median over
# all processes of the ring's own product for that ring and size (more robust than the
# process's own timing: one process in the Apple M1 run timed it 20% slow). Best cut-off per
# method, with the cut-off and number of levels in brackets.
function report(path)
    lines = readlines(path)
    header = split(lines[1], ',')
    # Fields are split on commas outside quotes (method names contain commas).
    fields(l) = [replace(m.match, "\"" => "") for m in eachmatch(r"\"[^\"]*\"|[^,]+", l)]
    rows = [Dict(zip(header, fields(l))) for l in lines[2:end]]
    med(v) = (s = sort(v); n = length(s); isodd(n) ? s[(n+1)÷2] : (s[n÷2] + s[n÷2+1]) / 2)
    for ring in unique(r["ring"] for r in rows)
        g = filter(r -> r["ring"] == ring, rows)
        Ns = sort(unique(parse(Int, r["N"]) for r in g))
        methods = [m for m in METHODS if any(r -> r["method"] == m, g)]
        println("\n### ", ring, "\n")
        println("| N | ring's `*` (s) | ", join(methods, " | "), " |")
        println("|---|---|", repeat("---|", length(methods)))
        for N in Ns
            gn = filter(r -> parse(Int, r["N"]) == N, g)
            base = med([parse(Float64, r["classical_time"]) for r in gn])
            cells = map(methods) do m
                rs = filter(r -> r["method"] == m && r["levels"] != "0", gn)
                isempty(rs) && return "–"
                best = argmin(r -> parse(Float64, r["time"]), rs)
                q = parse(Float64, best["time"]) / base
                s = @sprintf("%.2f (%s, %s)", q, best["cutoff"], best["levels"])
                q < 0.97 ? "**" * s * "**" : s
            end
            println("| ", N, " | ", @sprintf("%.3g", base), " | ", join(cells, " | "), " |")
        end
    end
end

function main()
    if !isempty(ARGS) && startswith(ARGS[1], "--report")
        rep = [a[10:end] for a in ARGS if startswith(a, "--report=")]
        report(isempty(rep) ? joinpath(RESULTS, "rings-$(Sys.CPU_NAME).csv") : rep[1])
        return
    end
    if !isempty(ARGS) && ARGS[1] == "--worker"
        ring, N, method, cutoff = ARGS[2], parse(Int, ARGS[3]), ARGS[4], parse(Int, ARGS[5])
        levels, tm, tc = worker(ring, N, method, cutoff)
        println("RESULT\t", levels, "\t", tm, "\t", tc)
        return
    end
    sel = [split(a[9:end], ',') for a in ARGS if startswith(a, "--rings=")]
    out = [a[7:end] for a in ARGS if startswith(a, "--out=")]
    path = isempty(out) ? joinpath(RESULTS, "rings-$(Sys.CPU_NAME).csv") : out[1]
    isfile(path) || write(path, "julia,ring,N,method,cutoff,levels,time,classical_time,ratio\n")
    for (ring, (sizes, cutoffs, rational)) in RINGS
        isempty(sel) || ring in sel[1] || continue
        for N in sizes, method in METHODS, c in cutoffs
            !rational && startswith(method, "48") && continue
            # A cut-off that leaves no level is the ring's own product: skip it.
            2c <= N || continue
            cmd = `$(Base.julia_cmd()) --project=$(@__DIR__) --startup-file=no $(@__FILE__) --worker $ring $N $method $c`
            res = try
                filter(startswith("RESULT"), readlines(cmd))
            catch e
                @warn "case failed" ring N method c exception = e
                continue
            end
            _, lv, tm, tc = split(only(res), '\t')
            tm, tc = parse(Float64, tm), parse(Float64, tc)
            line = join((VERSION, "\"$ring\"", N, "\"$method\"", c, lv, tm, tc, tm / tc), ',')
            open(io -> println(io, line), path, "a")
            @printf("%-14s N=%5d %-28s cutoff %4d levels %s: %.3f s / %.3f s = %.2f\n",
                    ring, N, method, c, lv, tm, tc, tm / tc)
        end
    end
end

main()
