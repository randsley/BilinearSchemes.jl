# The files of Perminov's catalogue used by the study of the whole catalogue, and their
# download. Included by the scripts of this folder; run on its own it downloads everything:
#
#   julia --project=. benchmark/catalogue/files.jl            # about 605 MB, resumes
#
# Files go to the package's own cache (`perminov_path`): each is checked against its git
# hash, and files already there are not downloaded again.
using BilinearSchemes, Downloads, JSON

const REPO = "dronperminov/FastMatrixMultiplication"
const REDUCED_INDEX = joinpath(@__DIR__, "reduced-index.tsv")

"The entries of lowest rank in each format (all of them on ties)."
function lowest_rank_entries()
    all_ = perminov_index()
    best = Dict{NTuple{3,Int},Int}()
    for e in all_
        best[e.format] = min(e.rank, get(best, e.format, typemax(Int)))
    end
    return filter(e -> e.rank == best[e.format], all_)
end

"""
The addition-reduced files (`read_perminov_reduced`) at the pinned commit. Their list is read
from GitHub's API once and kept in `reduced-index.tsv`.
"""
function reduced_entries()
    commit = perminov_commit()
    if !isfile(REDUCED_INDEX) || !startswith(readline(REDUCED_INDEX), "# commit $commit")
        url = "https://api.github.com/repos/$REPO/git/trees/$commit?recursive=1"
        tree = JSON.parse(String(take!(Downloads.download(url, IOBuffer()))))
        tree["truncated"] && error("git tree truncated")
        name = r"^schemes/(?:results|known)/.+/(\d+)x(\d+)x(\d+)_m(\d+)_.*reduced\.json$"
        rows = Tuple[]
        for e in tree["tree"]
            m = match(name, e["path"])
            (e["type"] == "blob" && m !== nothing) || continue
            push!(rows, (parse.(Int, Tuple(m.captures))..., "ZT", e["size"], e["sha"], e["path"]))
        end
        isempty(rows) && error("no addition-reduced files found at commit $commit")
        sort!(rows)
        open(REDUCED_INDEX, "w") do io
            println(io, "# commit $commit of github.com/$REPO (MIT licence): addition-reduced files")
            println(io, "# columns: n m p rank ring bytes git-blob-sha1 path")
            foreach(r -> println(io, join(r, '\t')), rows)
        end
    end
    return BilinearSchemes._read_index(REDUCED_INDEX)[2]
end

"Download `entries` with `ntasks` connections; returns the failures as `path => message`."
function fetch_all(entries; ntasks = 8)
    failures = Pair{String,String}[]
    todo = filter(e -> perminov_path(e; download = false) === nothing, entries)
    total, got, last_ = sum(e -> e.bytes, todo; init = 0), 0, time()
    println(length(entries) - length(todo), " files cached, ", length(todo), " to download (",
            round(total / 1e6; digits = 1), " MB)")
    asyncmap(todo; ntasks) do e
        try
            perminov_path(e)
            got += e.bytes
        catch err
            push!(failures, e.path => sprint(showerror, err))
        end
        if time() - last_ > 15
            last_ = time()
            println("  ", round(got / 1e6; digits = 1), " MB"); flush(stdout)
        end
    end
    return failures
end

# The accurate ⟨3,3,6⟩:40 of Dumas, Pernet and Sedoglavic in its three formats, from PLinOpt
# (github.com/jgdumas/plinopt, CeCILL-B); the catalogue has nothing below rank 42.
const PLINOPT_COMMIT = "ba46170fa9725cf81bd03cfb7c36a3c77c35320e"
const PLINOPT_336 = Dict(
    (3, 3, 6) => (L = "82c439f087e149e41cfcfef97392c51265e52175", R = "38f1b3af220c28b296dd868c229a0bf54a094c52",
                  P = "58186047819b34ee6301a5cf4d81aa85c5997d0e"),
    (3, 6, 3) => (L = "ee4eed0932b9b595d5156b72f6707cef0553ee90", R = "cefa22495558ea8eb877812a2711a1bab868d9ff",
                  P = "d0509142755465fee3701fd574d02f7eb28f8815"),
    (6, 3, 3) => (L = "cefa22495558ea8eb877812a2711a1bab868d9ff", R = "62dca5fba2727d86b7e6f19a38aeaffeff2895d6",
                  P = "ec70c100b358b9a6f80c246870e7ad4dad175f1d"))

"The accurate rank-40 scheme of `format`, downloaded once, hash-checked and verified."
function plinopt336(format)
    dir = mkpath(joinpath(BilinearSchemes._catalogue_cache(), "plinopt-" * PLINOPT_COMMIT))
    prefix = join(format, 'x') * "_40_DPS-accurate"
    for (x, sha) in pairs(PLINOPT_336[format])
        name = "$(prefix)_$x.sms"
        path = joinpath(dir, name)
        isfile(path) && continue
        url = "https://raw.githubusercontent.com/jgdumas/plinopt/$PLINOPT_COMMIT/data/$name"
        data = take!(Downloads.download(url, IOBuffer()))
        BilinearSchemes._git_blob_sha1(data) == sha || error("$url: unexpected content")
        write(path, data)
    end
    return read_sms(joinpath(dir, prefix), format; name = "dps40 " * join(format, 'x'))
end

if abspath(PROGRAM_FILE) == @__FILE__
    low, red = lowest_rank_entries(), reduced_entries()
    println(length(low), " lowest-rank files, ", length(red), " reduced files")
    failures = fetch_all([red; low])
    foreach(f -> println("FAILED ", f.first, ": ", f.second), failures)
    foreach(plinopt336, keys(PLINOPT_336))
    println(isempty(failures) ? "all files present" : "$(length(failures)) failures; run again")
    exit(isempty(failures) ? 0 : 1)
end
