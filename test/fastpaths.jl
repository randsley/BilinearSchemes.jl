# The faster verifier and greedy sharing against the plain versions they replaced, which are
# kept here as references.

function reference_failures(s::BilinearScheme)
    n, m, p = s.format
    U, V, W = Rational{BigInt}.(s.U), Rational{BigInt}.(s.V), Rational{BigInt}.(s.W)
    failures = NTuple{4,Int}[]
    for j in 1:p, k′ in 1:m, k in 1:m, i in 1:n
        c = W * (U[i+n*(k-1), :] .* V[k′+m*(j-1), :])
        want = zeros(Int, n * p)
        k == k′ && (want[i+n*(j-1)] = 1)
        c == want || push!(failures, (i, k, k′, j))
    end
    return failures
end

function reference_cse(rows::Vector{Vector{Pair{Int,S}}}, nvars::Int) where {S}
    rows = [copy(row) for row in rows]
    temps = Vector{Pair{Int,S}}[]
    counts = Dict{Tuple{Int,Int,S,S},Int}()
    while true
        empty!(counts)
        for row in rows, x in eachindex(row), y in x+1:lastindex(row)
            key, _ = BilinearSchemes._pairkey(row[x], row[y])
            counts[key] = get(counts, key, 0) + 1
        end
        best, bestcount = (0, 0, zero(S), zero(S)), 1
        for (key, c) in counts
            if c > bestcount || (c == bestcount && c > 1 && key < best)
                best, bestcount = key, c
            end
        end
        bestcount < 2 && break
        i, j, ai, aj = best
        push!(temps, Pair{Int,S}[i => ai, j => aj])
        t = nvars + length(temps)
        for row in rows
            x = findfirst(p -> first(p) == i, row)
            y = findfirst(p -> first(p) == j, row)
            (x === nothing || y === nothing) && continue
            key, λ = BilinearSchemes._pairkey(row[x], row[y])
            key == best || continue
            deleteat!(row, (x, y))
            push!(row, t => λ)          # t is the largest variable so far: row stays sorted
        end
    end
    return temps, rows
end

@testset "Verifier and sharing against their references" begin
    schemes = [classical_scheme(2, 3, 2), strassen(), strassen_winograd(), dps48(:rational),
               dps48(:accurate), dps48(:accurate_261), kron(strassen(), classical_scheme(1, 2, 3))]
    corrupt(X, idx, δ) = (Y = Rational{BigInt}.(X); Y[idx] += δ; Y)
    rng = Xoshiro(20261227)
    @testset "$(s.name)" for s in schemes
        @test verify(s).failures == reference_failures(s) == []
        for trial in 1:6
            # Zero and nonzero entries, small, fractional and huge changes (the last do not
            # fit in Int, so they take the BigInt path).
            δ = (1 // 1, -1 // 3, big(2)^70 // 1)[mod1(trial, 3)]
            f = rand(rng, 1:3)
            F = Any[Rational{BigInt}.(s.U), Rational{BigInt}.(s.V), Rational{BigInt}.(s.W)]
            F[f] = corrupt(F[f], rand(rng, eachindex(F[f])), δ)
            bad = BilinearScheme("corrupted", s.format, F...)
            found = verify(bad).failures
            @test !isempty(found)
            @test found == reference_failures(bad)
        end
        for S in (Rational{BigInt}, Rational{Int})
            U, W = S.(s.U), S.(s.W)
            for (rows, nv) in (([BilinearSchemes._sparse_column(U, q) for q in axes(U, 2)], size(U, 1)),
                               ([BilinearSchemes._sparse_row(W, i) for i in axes(W, 1)], size(W, 2)))
                @test BilinearSchemes._cse(rows, nv) == reference_cse(rows, nv)
            end
        end
    end
    # Coefficients that do not fit in Int once scaled: the general method takes over.
    h = big(2)^70 // 3
    rows = [[1 => h, 2 => h, 3 => 1 // big(5)], [1 => -h, 2 => -h], [2 => h, 3 => 1 // big(5)]]
    @test BilinearSchemes._cse(rows, 3) == reference_cse(rows, 3)
end
