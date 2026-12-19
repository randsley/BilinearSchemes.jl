# Verify a scheme exactly and report its properties and source.
#   julia --project=DIR scheme_report.jl --list --format=n,m,p [--ring=Q|Z|ZT]     nothing downloaded
#   … scheme_report.jl --format=n,m,p [--ring=Q|Z|ZT] [--rank=r]    from Perminov's catalogue (one small download)
#   … scheme_report.jl --builtin=strassen|strassen_winograd|rational|accurate|accurate_261
#   … scheme_report.jl --json=FILE                                  Perminov's full JSON format
#   … scheme_report.jl --sms=PREFIX --format=n,m,p                  PREFIX_L.sms, _R.sms, _P.sms

include(joinpath(@__DIR__, "common.jl"))

const BUILTIN = Dict("strassen" => strassen, "strassen_winograd" => strassen_winograd,
                     "rational" => () -> dps48(:rational), "accurate" => () -> dps48(:accurate),
                     "accurate_261" => () -> dps48(:accurate_261))

credit(e::PerminovEntry) = string(
    "github.com/dronperminov/FastMatrixMultiplication, commit ", perminov_commit(), ", ", e.path,
    " (MIT licence). ", startswith(e.path, "schemes/known/") ?
    "Found by others: credit the authors the catalogue's README names for the folder $(splitpath(e.path)[3]), and the catalogue (Perminov, arXiv:2603.02398)." :
    "Credit Perminov, arXiv:2603.02398.")

function main(args; io = stdout)
    o = options(args, ["list", "format", "ring", "rank", "builtin", "json", "sms"])
    count(k -> haskey(o, k), ("builtin", "json", "sms")) <= 1 || error("give one source only")
    format = haskey(o, "format") ? Tuple(parse.(Int, split(o["format"], ','))) : nothing
    format === nothing || length(format) == 3 || error("--format takes n,m,p")
    if haskey(o, "builtin")
        f = get(() -> error("--builtin must be one of $(join(sort(collect(keys(BUILTIN))), ", "))"), BUILTIN, o["builtin"])
        s, source = f(), "built in; its docstring names the paper to cite"
    elseif haskey(o, "json")
        s, source = read_perminov(o["json"]), "file $(o["json"]): credit its authors"
    elseif haskey(o, "sms")
        format === nothing && error("--sms needs --format=n,m,p")
        s, source = read_sms(o["sms"], format), "files $(o["sms"])_{L,R,P}.sms: credit their authors"
    else
        format === nothing && error("--format=n,m,p is required")
        entries = perminov_index(; format, ring = Symbol(get(o, "ring", "Q")))
        haskey(o, "rank") && filter!(e -> e.rank == parse(Int, o["rank"]), entries)
        if haskey(o, "list")
            println(io, "$(length(entries)) scheme(s) in the index at commit $(perminov_commit()):")
            foreach(e -> println(io, "  rank $(e.rank), ring $(e.ring), $(e.bytes) bytes, $(e.path)"), entries)
        end
        if isempty(entries)
            println(io, "The index has no such scheme in this order of n, m, p.")
            for q in unique((format[[1,3,2]], format[[2,1,3]], format[[2,3,1]], format[[3,1,2]], format[[3,2,1]]))
                n = q == format ? 0 : length(perminov_index(; format = q))
                n > 0 && println(io, "  It has $n for the permuted format $(join(q, ',')).")
            end
            return nothing
        end
        haskey(o, "list") && return nothing
        # The choice perminov_scheme makes: smallest rank, then ring, then file.
        order = Dict(:ZT => 1, :Z => 2, :Q => 3)
        e = argmin(e -> (e.rank, order[e.ring], e.bytes), entries)
        s, source = perminov_scheme(e), credit(e)
    end

    v = verify(s)
    n, m, p = s.format
    println(io, "Scheme ⟨$n,$m,$p⟩:$(rank(s)), $(s.name)")
    println(io, "Exact verification: ", v)
    isvalid_scheme(s) || return s
    @printf(io, "Multiplications: %d, against %d classical (%.3f)\n", rank(s), n * m * p, rank(s) / (n * m * p))
    @printf(io, "Exponent when used recursively: %.4f\n", recursive_exponent(s))
    naive, shared = addition_count(s), addition_count(SchemeProgram{Float64}(s))
    println(io, "Block additions per level: $(naive.total) written out; $(shared.total) with this package's sharing ",
            "(published programs may need fewer)")
    @printf(io, "Error-growth factor γ∞,2: %.3f (worst case; it does not rank typical errors)\n", growth_factor(s))
    n == m == p && @printf(io, "Error-bound exponent: %.3f\n", error_bound_exponent(s))
    h = 8
    plan = plan_fastmul(s, Float64, n * h, m * h, p * h; maxdepth = 1, cutoff = 1)
    @printf(io, "Workspace for one level: %.2f times the elements of A, B and C together\n",
            workspace_length(plan) / (h^2 * (n * m + m * p + n * p)))
    println(io, "Largest denominator of a coefficient: $(maximum(denominator, Iterators.flatten((s.U, s.V, s.W))))")
    println(io, "Source: $source")
    return s
end

abspath(PROGRAM_FILE) == @__FILE__() && main(ARGS)
