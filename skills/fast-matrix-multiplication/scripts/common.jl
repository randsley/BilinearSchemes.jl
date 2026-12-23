# Shared by the skill's scripts: options of the form --key=value, and a check that the
# package is there and recent enough.

using LinearAlgebra, Printf
try
    @eval using BilinearSchemes
catch
    println(stderr, "BilinearSchemes.jl cannot be loaded in this environment. Run the ",
            "script with --project=DIR, where DIR is an environment that has the package.")
    rethrow()
end
isdefined(BilinearSchemes, :fastmul_candidates) ||
    error("this skill needs BilinearSchemes.jl v0.4 or later; found $(pkgversion(BilinearSchemes))")

const TYPES = Dict("Float32" => Float32, "Float64" => Float64, "ComplexF32" => ComplexF32,
                   "ComplexF64" => ComplexF64, "BigFloat" => BigFloat, "Int64" => Int64)

# "--a=1 --b" → Dict("a" => "1", "b" => "true"); an unknown option is an error.
function options(args, allowed)
    out = Dict{String,String}()
    for a in args
        startswith(a, "--") || error("unexpected argument $a; options: $(join("--" .* allowed, ' '))")
        key, val = occursin('=', a) ? split(a[3:end], '='; limit = 2) : (a[3:end], "true")
        key in allowed || error("unknown option --$key; options: $(join("--" .* allowed, ' '))")
        out[key] = val
    end
    return out
end

# A yes/no option: absent or "false" is false; "--key" and "--key=true" are true.
function flag(o, key)
    v = get(o, key, "false")
    v in ("true", "false") || error("--$key is a switch: give --$key, --$key=true or --$key=false")
    return v == "true"
end

# The --memory-gb limit as a number of elements of type T, or nothing.
memorylimit(o, T) =
    haskey(o, "memory-gb") ? floor(Int, parse(Float64, o["memory-gb"]) * 1e9 / bytes(T)) : nothing

# "4096" → (4096, 4096, 4096); "M,K,N" for an M × K times a K × N matrix.
function sizes(s)
    v = parse.(Int, split(s, ','))
    length(v) in (1, 3) && all(>(0), v) || error("--size takes N or M,K,N")
    return length(v) == 1 ? (v[1], v[1], v[1]) : (v[1], v[2], v[3])
end

elementtype(s) = get(() -> error("--type must be one of $(join(sort(collect(keys(TYPES))), ", "))"), TYPES, s)
bytes(T) = isbitstype(T) ? sizeof(T) : 64      # BigFloat: rough size of one 256-bit number

function machine(io)
    println(io, "Package $(pkgversion(BilinearSchemes)), Julia $VERSION, CPU $(Sys.CPU_NAME), ",
            "BLAS $(join((basename(l.libname) for l in BLAS.get_config().loaded_libs), ", ")) ",
            "with $(BLAS.get_num_threads()) thread(s)")
end
