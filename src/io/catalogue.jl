# Lazy per-file downloads from Perminov's scheme catalogue, at the commit pinned in
# data/perminov-index.tsv. A file is downloaded on first use from raw.githubusercontent.com,
# checked against its git blob hash, and kept in a Scratch.jl space.

const _INDEX_PATH = joinpath(@__DIR__, "data", "perminov-index.tsv")
const _CATALOGUE_REPO = "dronperminov/FastMatrixMultiplication"
const _RING_ORDER = (:ZT, :Z, :Q)   # coefficients in {−1,0,1} ⊂ ℤ ⊂ ℚ

"""
    PerminovEntry

One scheme of Perminov's catalogue as listed in the package's index: `format` ⟨n,m,p⟩,
`rank`, `ring` (`:ZT` for coefficients in {−1, 0, 1}, `:Z` integers, `:Q` rationals),
`bytes` and `sha1` (git blob hash) of the JSON file, and its `path` in the repository.
"""
struct PerminovEntry
    format::NTuple{3,Int}
    rank::Int
    ring::Symbol
    bytes::Int
    sha1::String
    path::String
end

Base.show(io::IO, e::PerminovEntry) =
    print(io, "PerminovEntry(⟨", join(e.format, ","), "⟩:", e.rank, ", :", e.ring, ", \"",
          e.path, "\")")

const _INDEX = Ref{Union{Nothing,Tuple{String,Vector{PerminovEntry}}}}(nothing)

function _read_index(path = _INDEX_PATH)
    commit = ""
    entries = PerminovEntry[]
    for line in eachline(path)
        if startswith(line, "#")
            m = match(r"^# commit ([0-9a-f]{40})", line)
            m === nothing || (commit = m[1])
            continue
        end
        f = split(line, '\t')
        length(f) == 8 || throw(ArgumentError("$path: malformed line $(repr(line))"))
        push!(entries, PerminovEntry((parse(Int, f[1]), parse(Int, f[2]), parse(Int, f[3])),
                                     parse(Int, f[4]), Symbol(f[5]), parse(Int, f[6]),
                                     String(f[7]), String(f[8])))
    end
    isempty(commit) && throw(ArgumentError("$path: no commit line"))
    return commit, entries
end

function _index()
    idx = _INDEX[]
    if idx === nothing
        idx = _read_index()
        _INDEX[] = idx
    end
    return idx
end

function _ringrank(r::Symbol)
    k = findfirst(==(r), _RING_ORDER)
    k === nothing && throw(ArgumentError("ring must be one of $(_RING_ORDER), got :$r"))
    return k
end

"""
    perminov_index(; format = nothing, ring = :Q, maxrank = typemax(Int))

The schemes of Perminov's flip-graph catalogue [Perminov2026](@cite) that
[`perminov_scheme`](@ref) can download: the full-format JSON files under `schemes/results/`
and `schemes/known/` (schemes by others, gathered there) of
github.com/dronperminov/FastMatrixMultiplication (MIT licence) at the commit recorded in the
package (see [`perminov_commit`](@ref)). Returns a vector of [`PerminovEntry`](@ref), sorted
by format, then rank. Nothing is downloaded.

`format = (n, m, p)` keeps that format only; `ring` keeps schemes whose coefficients lie in
`ring` (`:ZT` ⊂ `:Z` ⊂ `:Q`, so the default keeps all); `maxrank` bounds the rank.

```jldoctest
julia> perminov_index(format = (3, 3, 3))
3-element Vector{PerminovEntry}:
 PerminovEntry(⟨3,3,3⟩:23, :Z, "schemes/known/alpha_tensor/3x3x3_m23_Z.json")
 PerminovEntry(⟨3,3,3⟩:23, :ZT, "schemes/known/a_60_addition/3x3x3_m23_additions60_ZT.json")
 PerminovEntry(⟨3,3,3⟩:23, :ZT, "schemes/results/naive_addition_reduced_ZT/3x3x3_m23_c88_ZT.json")

julia> length(perminov_index(ring = :ZT, maxrank = 100)) > 100
true
```
"""
function perminov_index(; format = nothing, ring::Symbol = :Q, maxrank::Integer = typemax(Int))
    k = _ringrank(ring)
    _, entries = _index()
    return filter(entries) do e
        (format === nothing || e.format == Tuple(format)) && _ringrank(e.ring) <= k &&
            e.rank <= maxrank
    end
end

"""
    perminov_commit()

The commit of github.com/dronperminov/FastMatrixMultiplication that the package's index of
the catalogue, and so every download, refers to.
"""
perminov_commit() = first(_index())

# Base URL of the files: raw.githubusercontent.com at the pinned commit, or
# ENV["FMM_PERMINOV_URL"] (a mirror, e.g. a file:// URL in tests).
_catalogue_url(commit) =
    get(ENV, "FMM_PERMINOV_URL", "https://raw.githubusercontent.com/$_CATALOGUE_REPO/$commit")

# Where downloaded files are kept: a Scratch.jl space, removed by Pkg.gc() once the package is
# uninstalled. ENV["FMM_PERMINOV_CACHE"] overrides it (tests).
_catalogue_cache() = get(() -> @get_scratch!("perminov"), ENV, "FMM_PERMINOV_CACHE")

# Git's hash of a file's content: SHA-1 of "blob <bytes>\0" followed by the content.
function _git_blob_sha1(data::AbstractVector{UInt8})
    ctx = SHA.SHA1_CTX()
    SHA.update!(ctx, Vector{UInt8}("blob $(length(data))\0"))
    SHA.update!(ctx, data)
    return bytes2hex(SHA.digest!(ctx))
end

"""
    perminov_path(entry::PerminovEntry; download = true)

The local path of the scheme file of `entry`, downloading it first if it is not in the
cache (a Scratch.jl space of the package). The download is checked against the git hash
recorded in the index and only then moved into the cache, so the cache never holds a
partial or altered file. With `download = false`, returns `nothing` when the file is not
cached.
"""
function perminov_path(e::PerminovEntry; download::Bool = true)
    commit = perminov_commit()
    local_path = joinpath(_catalogue_cache(), commit, splitpath(e.path)...)
    isfile(local_path) && return local_path
    download || return nothing
    url = _catalogue_url(commit) * "/" * e.path
    mkpath(dirname(local_path))
    tmp, io = mktemp(dirname(local_path))
    try
        try
            Downloads.download(url, io)
        catch err
            throw(ErrorException("could not download $url: $(sprint(showerror, err))"))
        end
        close(io)
        data = read(tmp)
        h = _git_blob_sha1(data)
        h == e.sha1 || throw(ErrorException(
            "$url: content does not match the index (git hash $h, expected $(e.sha1))"))
        mv(tmp, local_path; force = true)
    finally
        isopen(io) && close(io)
        isfile(tmp) && rm(tmp)
    end
    return local_path
end

"""
    perminov_scheme(n, m, p; ring = :Q, rank = nothing, T = Rational{Int})
    perminov_scheme(entry::PerminovEntry; T = Rational{Int})

A scheme for ⟨n,m,p⟩ from Perminov's catalogue [Perminov2026](@cite), downloaded on first
use (see [`perminov_path`](@ref)), read with [`read_perminov`](@ref) and so verified exactly.
Chooses the smallest rank with coefficients in `ring` (`:ZT` ⊂ `:Z` ⊂ `:Q`); among equal
ranks, the smallest coefficient ring, then the smallest file. `rank` asks for that rank.
Throws an `ArgumentError` if the index has no such scheme (see [`perminov_index`](@ref)).

```julia
julia> s = perminov_scheme(3, 3, 3; ring = :ZT);   # downloads about 4 KB once

julia> s.format, rank(s)
((3, 3, 3), 23)
```
"""
function perminov_scheme(n::Integer, m::Integer, p::Integer; ring::Symbol = :Q,
                         rank::Union{Nothing,Integer} = nothing, T::Type = Rational{Int})
    cands = perminov_index(; format = (n, m, p), ring)
    rank === nothing || filter!(e -> e.rank == rank, cands)
    isempty(cands) && throw(ArgumentError(
        "the catalogue index has no ⟨$n,$m,$p⟩ scheme" *
        (rank === nothing ? "" : " of rank $rank") * " with coefficients in :$ring"))
    best = argmin(e -> (e.rank, _ringrank(e.ring), e.bytes), cands)
    return perminov_scheme(best; T)
end

perminov_scheme(e::PerminovEntry; T::Type = Rational{Int}) = read_perminov(perminov_path(e); T)
