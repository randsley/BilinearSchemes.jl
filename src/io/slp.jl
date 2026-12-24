# Reader for PLinOpt's straight-line programs (.slp): statements `name := expression;` with
# + - * /, parentheses, integers and variables. Every expression must be linear in the inputs.

# Value of an expression: terms in the order written, and a constant part (for coefficients).
struct _Linear
    terms::_Terms
    constant::Rational{BigInt}
end
_scaled(x::_Linear, c) = _Linear(_Terms([v => c * a for (v, a) in x.terms]), c * x.constant)
function _added(x::_Linear, y::_Linear)
    terms = copy(x.terms)
    for (v, c) in y.terms
        i = findfirst(t -> first(t) == v, terms)
        i === nothing ? push!(terms, v => c) : (terms[i] = v => last(terms[i]) + c)
    end
    return _Linear(filter!(t -> !iszero(last(t)), terms), x.constant + y.constant)
end

mutable struct _SLPParser
    tokens::Vector{String}
    pos::Int
    lookup::Any              # name -> _Linear
    path::String
end
_slperror(p::_SLPParser, msg) =
    throw(ArgumentError("$(p.path): $msg in \"$(join(p.tokens))\""))
_peek(p::_SLPParser) = p.pos <= length(p.tokens) ? p.tokens[p.pos] : ""
_next!(p::_SLPParser) = (t = _peek(p); p.pos += 1; t)

function _sum!(p::_SLPParser)::_Linear
    x = _product!(p)
    while _peek(p) in ("+", "-")
        op = _next!(p)
        y = _product!(p)
        x = _added(x, op == "+" ? y : _scaled(y, -1))
    end
    return x
end

function _product!(p::_SLPParser)::_Linear
    x = _factor!(p)
    while _peek(p) in ("*", "/")
        op = _next!(p)
        y = _factor!(p)
        if op == "/"
            isempty(y.terms) && !iszero(y.constant) || _slperror(p, "division by zero or by a variable")
            x = _scaled(x, inv(y.constant))
        elseif isempty(y.terms)
            x = _scaled(x, y.constant)
        elseif isempty(x.terms)
            x = _scaled(y, x.constant)
        else
            _slperror(p, "product of two variables")
        end
    end
    return x
end

function _factor!(p::_SLPParser)::_Linear
    t = _next!(p)
    t == "-" && return _scaled(_factor!(p), -1)
    if t == "("
        x = _sum!(p)
        _next!(p) == ")" || _slperror(p, "unbalanced parenthesis")
        return x
    end
    isempty(t) && _slperror(p, "missing operand")
    isdigit(first(t)) && return _Linear(_Terms(), parse(BigInt, t) // 1)
    isletter(first(t)) && return p.lookup(t)
    return _slperror(p, "unexpected \"$t\"")
end

# "o12" with prefix 'o' -> 13; nothing for other names.
function _slpindex(name, prefix)
    startswith(name, prefix) || return nothing
    digits = SubString(name, 2)
    all(isdigit, digits) || return nothing
    i = tryparse(Int, digits)       # nothing for "o" alone or an absurdly large number
    return i === nothing ? nothing : i + 1
end

# One program: (temps, rows) over inputs i0 … i(nin-1), rows for outputs o0 … o(nout-1), with
# nout the number of outputs assigned unless given. Copies and scalings become coefficients;
# a value of more than one term becomes a temporary, or a row if its only use is one output.
function _read_slp(path::AbstractString, nin::Int, nout::Union{Nothing,Int} = nothing)
    text = join((first(split(l, '#'; limit = 2)) for l in eachline(path)), '\n')
    env = Dict{String,_Linear}()
    temps = _Terms[]
    function lookup(name)
        haskey(env, name) && return env[name]
        i = _slpindex(name, 'i')
        i !== nothing && 1 <= i <= nin && return _Linear(_Terms([i => 1]), 0)
        throw(ArgumentError("$path: \"$name\" is used before it is defined, or is not one of the $nin inputs"))
    end
    for stmt in split(text, ';')
        isempty(strip(stmt)) && continue
        parts = split(stmt, ":=")
        name = strip(parts[1])
        length(parts) == 2 && occursin(r"^[A-Za-z]+[0-9]*$", name) ||
            throw(ArgumentError("$path: not an assignment: \"$(strip(stmt))\""))
        occursin(r"^[A-Za-z0-9+\-*/()\s]*$", parts[2]) ||
            throw(ArgumentError("$path: unexpected character in \"$(strip(stmt))\""))
        p = _SLPParser([m.match for m in eachmatch(r"[A-Za-z]+[0-9]*|[0-9]+|[+\-*/()]", parts[2])], 1, lookup, path)
        x = _sum!(p)
        p.pos > length(p.tokens) || _slperror(p, "unexpected \"$(_peek(p))\"")
        iszero(x.constant) || _slperror(p, "a constant term")
        if length(x.terms) > 1
            push!(temps, x.terms)
            x = _Linear(_Terms([nin + length(temps) => 1]), 0)
        end
        env[name] = x
    end
    outputs = Dict(_slpindex(k, 'o') => v.terms for (k, v) in env if _slpindex(k, 'o') !== nothing)
    nout = something(nout, length(outputs))
    issetequal(keys(outputs), 1:nout) ||
        throw(ArgumentError("$path: expected the outputs o0 to o$(nout - 1)"))
    return _tidy(temps, [copy(outputs[q]) for q in 1:nout], nin)
end

# Drop temporaries that nothing uses, and move the definition of one whose only use is a
# single output into that output.
function _tidy(temps, rows, nin)
    uses = zeros(Int, length(temps))
    count!(terms, d) = foreach(((v, _),) -> v > nin && (uses[v-nin] += d), terms)
    foreach(t -> count!(t, 1), rows)
    foreach(t -> count!(t, 1), temps)
    for t in length(temps):-1:1
        uses[t] == 0 && count!(temps[t], -1)
    end
    for (q, row) in enumerate(rows)
        length(row) == 1 || continue
        v, c = row[1]
        v > nin && uses[v-nin] == 1 || continue
        rows[q] = _Terms([w => c * a for (w, a) in temps[v-nin]])
        uses[v-nin] = 0
    end
    new = cumsum(uses .> 0)
    renumber(terms) = _Terms([(v > nin ? nin + new[v-nin] : v) => c for (v, c) in terms])
    return _Terms[renumber(temps[t]) for t in eachindex(temps) if uses[t] > 0], _Terms[renumber(t) for t in rows]
end

# The input indices of `terms` replaced by map[index]; temporaries keep theirs.
_relabel(terms::_Terms, map) = _Terms([(v <= length(map) ? map[v] : v) => c for (v, c) in terms])
# Row-major index of a block of an a × b block matrix -> its column-major index.
_colmajor(a, b) = [i + a * (j - 1) for i in 1:a for j in 1:b]

"""
    read_slp(prefix, (n, m, p); name = basename(prefix), T = Rational{Int})
    read_slp(Lpath, Rpath, Ppath, (n, m, p); name, T = Rational{Int})

Read a ⟨n,m,p⟩ scheme with shared additions from the three straight-line programs of PLinOpt
[PLinOpt](@cite) (`prefix * "_L.slp"`, `_R.slp`, `_P.slp`) into a [`ReducedScheme`](@ref), and
[`verify`](@ref) it. The rank is the number of outputs of the `L` file.

A program is a list of assignments `name := expression;` with inputs `i0, i1, …`, outputs
`o0, o1, …`, any other names for intermediate values, `+ - * /`, parentheses and integers; `#`
starts a comment. Names may be assigned again. As in [`read_sms`](@ref), `L` and `R` compute the
operands of the products from `A` and `B`, and `P` computes `C` from the products, with the
matrices vectorised row-major. An `ArgumentError` is thrown for anything else, such as a
product of two variables, and if the scheme does not verify.

Scalings are merged into coefficients, which is exact; the additions and their order within
an assignment are those of the file. (When the program runs, additions into `C` happen in the
order in which the products are ready.) Alternative-basis programs (`ALT`, `CoB`) do not verify
on their own and are refused.
"""
function read_slp(prefix::AbstractString, format::NTuple{3,Integer};
                  name::AbstractString = basename(prefix), T::Type = Rational{Int})
    return _reduced_slp(prefix * "_L.slp", prefix * "_R.slp", prefix * "_P.slp", format, name,
                        T, basename(prefix) * ".slp")
end

read_slp(Lpath::AbstractString, Rpath::AbstractString, Ppath::AbstractString,
         format::NTuple{3,Integer}; name::AbstractString = basename(Lpath), T::Type = Rational{Int}) =
    _reduced_slp(Lpath, Rpath, Ppath, format, name, T, basename(Lpath))

function _reduced_slp(Lpath, Rpath, Ppath, format, name, ::Type{T}, source) where {T}
    n, m, p = Int.(format)
    all(>(0), (n, m, p)) || throw(ArgumentError("format must be positive, got $format"))
    tl, L = _read_slp(Lpath, n * m)
    r = length(L)
    tr, R = _read_slp(Rpath, m * p, r)
    tp, P = _read_slp(Ppath, r, n * p)
    a, b, c = _colmajor(n, m), _colmajor(m, p), _colmajor(n, p)
    return ReducedScheme{T}(name, (n, m, p), source,
                            (_Terms[_relabel(t, a) for t in tl], _Terms[_relabel(t, b) for t in tr], tp),
                            (_Terms[_relabel(t, a) for t in L], _Terms[_relabel(t, b) for t in R],
                             P[invperm(c)]))
end
