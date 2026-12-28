using BilinearSchemes
using LinearAlgebra
using Random
using Test
using Aqua
# JET is absent on Julia nightly (CI drops it: no JET release supports nightly).
const HAS_JET = Base.find_package("JET") !== nothing
if HAS_JET
    using JET
end

const BUILTINS = [classical_scheme(2, 2, 2), classical_scheme(2, 3, 4), strassen(),
                  strassen_winograd(), dps48(:rational), dps48(:accurate),
                  dps48(:accurate_261)]

@testset "BilinearSchemes" begin
    @testset "Code quality (Aqua)" begin
        Aqua.test_all(BilinearSchemes)
    end
    @testset "Static analysis (JET)" begin
        if HAS_JET
            JET.test_package(BilinearSchemes;
                             target_modules = (BilinearSchemes,))
        else
            @test_skip "JET not installed (Julia nightly)"
        end
    end

    @testset "BilinearScheme constructor" begin
        @test_throws DimensionMismatch BilinearScheme("bad", (2, 2, 2), zeros(Int, 4, 7),
                                                      zeros(Int, 4, 6), zeros(Int, 4, 7))
        @test_throws ArgumentError BilinearScheme("bad", (0, 2, 2), zeros(Int, 0, 1),
                                                  zeros(Int, 4, 1), zeros(Int, 0, 1))
        @test rank(strassen()) == 7
        @test rank(dps48()) == 48
        @test eltype(dps48().U) == Rational{Int}
    end

    @testset "Exact verification: $(s.name) $(s.format)" for s in BUILTINS
        v = verify(s)
        @test isempty(v.failures)
        @test isvalid_scheme(s)
    end

    @testset "48 schemes have dyadic coefficients" begin
        for v in (:rational, :accurate, :accurate_261), X in (dps48(v).U, dps48(v).V, dps48(v).W), c in X
            @test ispow2(denominator(c))
        end
    end

    @testset "Corrupted coefficient fails: $(s.name)" for s in BUILTINS
        # Changing any single nonzero coefficient breaks the Brent equations, because each
        # elementary pair singles out one product term. Try every factor matrix.
        for which in (:U, :V, :W)
            X = copy(getfield(s, which))
            idx = findfirst(!iszero, X)
            X[idx] += 1
            U, V, W = which == :U ? (X, s.V, s.W) : which == :V ? (s.U, X, s.W) : (s.U, s.V, X)
            bad = BilinearScheme(s.name * " corrupted", s.format, U, V, W)
            @test !isvalid_scheme(bad)
        end
    end

    @testset "Exact evaluation with non-commuting blocks: $(s.name)" for s in BUILTINS
        # depth ≥ 1 with blocks bigger than 1×1 means every product has matrix factors, so
        # this checks that evaluate never assumes commuting entries. Rational{BigInt} entries
        # make the comparison exact (no tolerance needed).
        n, m, p = s.format
        rng = Xoshiro(20261207)
        for depth in 1:2, blk in (1, 2, 3)
            depth == 2 && n == 4 && blk == 3 && continue   # 48×48 at depth 2: slow, skip
            A = Rational{BigInt}.(rand(rng, -9:9, n^depth * blk, m^depth * blk))
            B = Rational{BigInt}.(rand(rng, -9:9, m^depth * blk, p^depth * blk))
            @test evaluate(s, A, B; depth) == A * B
        end
        A = rand(rng, -9:9, n, m)
        @test evaluate(s, A, rand(rng, -9:9, m, p); depth = 0) isa Matrix{Int}
    end

    @testset "An evaluator with swapped factors fails the block check" begin
        # One level of evaluate, but multiplying (B combination) × (A combination). With
        # scalar (1×1) blocks entries commute and it still gives A * B; with matrix blocks it
        # must not. This is the negative control for the block-entry check above.
        function swapped_evaluate(s, A, B)
            n, m, p = s.format
            a, k, b = size(A, 1) ÷ n, size(A, 2) ÷ m, size(B, 2) ÷ p
            C = zeros(eltype(A), size(A, 1), size(B, 2))
            S, R = similar(A, a, k), similar(B, k, b)
            for r in 1:rank(s)
                BilinearSchemes._combine!(S, view(s.U, :, r), A, n, a, k)
                BilinearSchemes._combine!(R, view(s.V, :, r), B, m, k, b)
                P = R * S
                for idx in axes(s.W, 1)
                    w = s.W[idx, r]
                    iszero(w) && continue
                    i, j = BilinearSchemes._blockindex(idx, n)
                    view(C, (i-1)*a+1:i*a, (j-1)*b+1:j*b) .+= w .* P
                end
            end
            return C
        end
        rng = Xoshiro(1)
        for s in (strassen(), strassen_winograd(), dps48())
            n = s.format[1]
            A1 = Rational{BigInt}.(rand(rng, -9:9, n, n)); B1 = Rational{BigInt}.(rand(rng, -9:9, n, n))
            @test swapped_evaluate(s, A1, B1) == A1 * B1          # 1×1 blocks: commute
            A = Rational{BigInt}.(rand(rng, -9:9, 2n, 2n)); B = Rational{BigInt}.(rand(rng, -9:9, 2n, 2n))
            @test swapped_evaluate(s, A, B) != A * B              # 2×2 blocks: caught
            @test evaluate(s, A, B) == A * B
        end
    end

    @testset "Floating point: error is O(eps) for well-scaled inputs" begin
        # Tolerance: the normwise error of a bilinear scheme applied ℓ times is bounded by
        # f(N, ℓ) ⋅ eps(T) ⋅ ‖A‖‖B‖, with f growing geometrically in ℓ [Bini1980, Ballard2016].
        # The accuracy study (docs/src/accuracy.md) measures at most 15 eps for every built-in
        # at N = 256 and up to 6 levels of a 2×2 scheme or 3 of a 4×4 one; here N ≤ 64 and
        # ℓ ≤ 2. 10⁴ ⋅ eps leaves three orders of margin; a wrong coefficient gives an O(1) error.
        rng = Xoshiro(7)
        for T in (Float32, Float64), s in BUILTINS
            n, m, p = s.format
            depth = 2
            A = rand(rng, T, n^depth * 4, m^depth * 4) .* 2 .- 1
            B = rand(rng, T, m^depth * 4, p^depth * 4) .* 2 .- 1
            C = evaluate(s, A, B; depth)
            @test eltype(C) == T
            ref = Float64.(big.(A) * big.(B))
            @test norm(C - ref) / (norm(A) * norm(B)) <= 1e4 * eps(T)
        end
    end

    @testset "Growth factors reproduce Table 2 of Dumas, Pernet & Sedoglavic 2026" begin
        # Table 2 of arXiv:2603.18699 v3, γ_{p,q} for (p,q) = (∞,∞), (∞,2), (2,∞), (2,2), kept
        # as printed. The paper rounds to the printed digits (mostly upwards: 4 + 2√2 =
        # 6.82843 is printed 6.829), so the tolerance is one unit in the last printed digit.
        table = [
            (strassen(),           ("12", "6.829", "17.889", "10.453")),
            (strassen_winograd(),  ("18", "8", "31.241", "14")),
            (dps48(:rational),     ("288", "38.163", "1032.0", "139.906")),
            (dps48(:accurate),     ("148", "25.456", "515", "91.21")),
        ]
        ulp_printed(t) = occursin('.', t) ? 10.0^(-length(split(t, '.')[2])) : 1.0
        for (s, printed) in table
            for ((p, q), t) in zip(((Inf, Inf), (Inf, 2), (2, Inf), (2, 2)), printed)
                @test abs(growth_factor(s; p, q) - parse(Float64, t)) <= ulp_printed(t)
            end
        end
        # Exact values where a closed form is known; tolerance a few eps for the Float64 sums.
        @test growth_factor(strassen()) ≈ 4 + 2√2 rtol = 4eps()
        @test growth_factor(dps48(:accurate_261)) ≈ 16√2 rtol = 4eps()
        @test error_bound_exponent(dps48(:accurate_261)) ≈ 2.25 rtol = 4eps()
        # The paper's headline exponents (log₄ γ∞,₂ ≈ 2.335 for the accurate variant).
        @test round(error_bound_exponent(dps48(:accurate)), digits = 3) == 2.335
        @test round(error_bound_exponent(strassen()), digits = 3) == 2.772
        # The classical algorithm: each C entry sums m unit products, so γ∞,₂ = m.
        @test growth_factor(classical_scheme(3, 3, 3)) == 3
        @test_throws ArgumentError error_bound_exponent(classical_scheme(2, 3, 4))
        @test_throws ArgumentError growth_factor(strassen(); q = 0.5)
    end

    @testset "kron composes schemes" begin
        S, C = strassen(), classical_scheme(2, 3, 4)
        smalls = (strassen(), strassen_winograd(), classical_scheme(2, 2, 2), C,
                  classical_scheme(1, 2, 3))
        for a in smalls, b in smalls
            k = kron(a, b)
            @test k.format == a.format .* b.format
            @test rank(k) == rank(a) * rank(b)
            @test isvalid_scheme(k)
        end
        # A 48 scheme as the outer and as the inner level (the ⟨8,8,8⟩ products take ~30 s
        # to verify, so the partner here is the rank-1 ⟨1,2,1⟩ scheme).
        @test isvalid_scheme(kron(dps48(:accurate), classical_scheme(1, 2, 1)))
        @test isvalid_scheme(kron(classical_scheme(1, 2, 1), dps48(:rational)))
        # The rank-1 ⟨1,1,1⟩ scheme is the identity, and kron is associative: both check
        # that the row and product orderings are consistent.
        id1 = classical_scheme(1, 1, 1)
        for k in (kron(S, id1), kron(id1, S))
            @test (k.U, k.V, k.W) == (S.U, S.V, S.W)
        end
        l, r = kron(kron(S, C), S), kron(S, kron(C, S))
        @test (l.U, l.V, l.W) == (r.U, r.V, r.W)
        # Strassen ⊗ Strassen is rank 49; growth factors multiply (Float64 sums, so a few
        # eps); the coefficient type promotes.
        SS = kron(S, S)
        @test rank(SS) == 49
        for (p, q) in ((Inf, Inf), (Inf, 2), (2, Inf), (2, 2))
            @test growth_factor(SS; p, q) ≈ growth_factor(S; p, q)^2 rtol = 8eps()
        end
        @test eltype(kron(S, dps48(:rational)).U) == Rational{Int}
        # Applying the composed scheme once is exact like applying S twice.
        A = Rational{BigInt}.(rand(Xoshiro(11), -9:9, 8, 8))
        B = Rational{BigInt}.(rand(Xoshiro(12), -9:9, 8, 8))
        @test evaluate(SS, A, B; depth = 1) == evaluate(S, A, B; depth = 3) == A * B
    end

    @testset "Recursive exponent and addition counts" begin
        @test recursive_exponent(strassen()) ≈ log2(7) rtol = 2eps()
        @test recursive_exponent(dps48(:rational)) ≈ log(4, 48) rtol = 2eps()
        @test recursive_exponent(classical_scheme(2, 3, 4)) ≈ 3 rtol = 2eps()
        # Known naive counts: Strassen 18; classical ⟨n,m,p⟩ needs np(m - 1).
        @test addition_count(strassen()) == (A = 5, B = 5, C = 8, total = 18, scalings = 0)
        @test addition_count(classical_scheme(2, 3, 4)).total == 2 * 4 * 2
        @test addition_count(classical_scheme(2, 3, 4)).A == 0
        @test addition_count(strassen_winograd()).total == 24
        # Counts of a composed scheme: nnz is multiplicative over kron.
        S = strassen()
        nzU = count(!iszero, S.U)
        @test addition_count(kron(S, S)).A == nzU^2 - 49
        @test addition_count(dps48(:rational)).scalings > 0
    end

    @testset "read_sms" begin
        dir = mktempdir()
        # Strassen in PLinOpt's row-major, one-row-per-product form, written from the scheme.
        s = strassen()
        rm(i, j, cols) = (i - 1) * cols + j
        L = zeros(Int, 7, 4); R = zeros(Int, 7, 4); P = zeros(Int, 4, 7)
        for i in 1:2, j in 1:2
            L[:, rm(i, j, 2)] = s.U[i+2(j-1), :]
            R[:, rm(i, j, 2)] = s.V[i+2(j-1), :]
            P[rm(i, j, 2), :] = s.W[i+2(j-1), :]
        end
        function write_sms(path, X)
            open(path, "w") do io
                println(io, "# test matrix")
                println(io, size(X, 1), " ", size(X, 2), " R")
                for i in axes(X, 1), j in axes(X, 2)
                    iszero(X[i, j]) || println(io, i, " ", j, " ", X[i, j])
                end
                println(io, "0 0 0")
            end
        end
        write_sms(joinpath(dir, "s_L.sms"), L)
        write_sms(joinpath(dir, "s_R.sms"), R)
        write_sms(joinpath(dir, "s_P.sms"), P)
        t = read_sms(joinpath(dir, "s"), (2, 2, 2))
        @test t.U == s.U && t.V == s.V && t.W == s.W
        # Same files under the wrong convention (L and R swapped) must not verify.
        @test_throws ArgumentError read_sms(joinpath(dir, "s_R.sms"), joinpath(dir, "s_L.sms"),
                                            joinpath(dir, "s_P.sms"), (2, 2, 2))
        @test_throws ArgumentError dps48(:nonexistent)
    end

    @testset "ReducedScheme: published sharing of additions" begin
        # Strassen–Winograd written as three programs for this test, with a comment, a name
        # assigned twice, a leading minus, parentheses, and a product scaled by 2 and back.
        progs = (L = """
                 # operands of the products
                 t1:=i2+i3; o4:=t1*2;
                 t1:=t1-i0;  # assigned again
                 o5:=t1; o6:=-i2+i0; o2:=i1-t1;
                 o0:=i0; o1:=i1; o3:=i3;
                 """,
                 R = "x1:=i1-i0;o4:=x1;x2:=i3-x1;o5:=x2;o6:=i3-i1;o3:=x2-i2;o0:=i0;o1:=i2;o2:=i3;",
                 P = "o0:=i0+i1;u:=i0+i5;w:=u+i6;o1:=u+(i4+i2*2)/2;o2:=w-i3;o3:=w+i4/2;")
        dir = mktempdir()
        function write_slp(; kw...)
            for (k, text) in pairs(merge(progs, values(kw)))
                write(joinpath(dir, "sw_$k.slp"), text)
            end
            return joinpath(dir, "sw")
        end
        sw = read_slp(write_slp(), (2, 2, 2))
        @test sw isa ReducedScheme{Rational{Int}} && isempty(verify(sw)) && rank(sw) == 7
        @test addition_count(sw) == (A = 4, B = 4, C = 7, total = 15)
        @test sw.scheme.U[:, 5] == [0, 2, 0, 2] && sw.scheme.W[:, 5] == [0, 0, 1//2, 1//2]
        @test occursin("15 additions, from sw.slp", sprint(show, sw))
        # Refused programs; each message names the file.
        for bad in ("o0:=i0*i1;", "o0:=t9;", "o0:=i7;", "o0:=i0+1;", "o0:=(i0+i1;", "o0=i0;",
                    "o0:=i0/0;", "o0:=1/i0;", "o0:=i0;o2:=i1;", "o0:=i0 i1;", "o0:=i0^2;", "o0:=;")
            err = try read_slp(write_slp(L = bad), (2, 2, 2)); nothing catch e; e end
            @test err isa ArgumentError && occursin("sw_L.slp", err.msg)
        end
        # Valid programs of a wrong scheme: L and R swapped, one sign changed.
        @test_throws ArgumentError read_slp(write_slp(L = progs.R, R = progs.L), (2, 2, 2))
        @test_throws ArgumentError read_slp(write_slp(P = replace(progs.P, "w-i3" => "w+i3")), (2, 2, 2))

        # Two files of Perminov's catalogue; the counts are those the files state.
        data = joinpath(@__DIR__, "data", "perminov")
        file2 = joinpath(data, "2x2x2_m7_cr15_cn24_ZT_reduced.json")
        p2 = read_perminov_reduced(file2)
        p3 = read_perminov_reduced(joinpath(data, "3x3x3_m23_cr55_cn122_ZT_reduced.json"))
        @test addition_count(p2).total == 15 && addition_count(p3).total == 55
        @test addition_count(p2.scheme).total == 24 && addition_count(p3.scheme).total == 122
        @test_throws ArgumentError read_perminov(file2)
        @test_throws ArgumentError read_perminov_reduced(joinpath(data, "2x2x2_m7_ZT.json"))
        edited(pairs...) = (f = joinpath(dir, "e.json"); write(f, replace(read(file2, String), pairs...)); f)
        @test_throws ArgumentError read_perminov_reduced(edited("\"z2\": false" => "\"z2\": true"))
        @test_throws ArgumentError read_perminov_reduced(edited("\"index\": 5" => "\"index\": 50"))
        @test_throws ArgumentError read_perminov_reduced(edited("\"value\": -1" => "\"value\": 1"))
        # A temporary that nothing uses is dropped.
        unused = read_perminov_reduced(edited(
            "\"w_fresh\": [" => "\"w_fresh\": [", "{\"index\": 7, \"value\": -1}]\n    ]" =>
            "{\"index\": 7, \"value\": -1}],\n [{\"index\": 0, \"value\": 1}, {\"index\": 1, \"value\": 1}]\n    ]"))
        @test addition_count(unused).total == 15

        rng = Xoshiro(20261224)
        for s in (sw, p2, p3)
            n, m, p = s.scheme.format
            prog = SchemeProgram(s, Rational{BigInt})
            @test prog.sharing == s.source && prog.scheme_hash == scheme_hash(s) == scheme_hash(s.scheme)
            @test addition_count(prog).total == addition_count(s).total
            # Rectangular blocks: entries do not commute and swapped operands do not conform.
            A = Rational{BigInt}.(rand(rng, -9:9, 3n, 2m))
            B = Rational{BigInt}.(rand(rng, -9:9, 2m, 4p))
            @test run_program(prog, A, B) == A * B
            @test SchemeProgram(s, Float64; cse = false).sharing == "none"
            @test addition_count(SchemeProgram(s, Float64; cse = false)).total == addition_count(s.scheme).total
            # The recursive driver, with peeling, alone and mixed with a plain scheme.
            A, B = rand(rng, -9:9, 2n^2 + 1, 2m^2 + 1) .// 1, rand(rng, -9:9, 2m^2 + 1, 2p^2 + 1) .// 1
            @test fastmul(A, B; scheme = s, cutoff = 1) == A * B
            @test fastmul(A, B; scheme = [s, strassen()], cutoff = 1) == A * B
            # No allocations with a plan; error within the bound of the scheme.
            A, B = randn(rng, 16n^2, 16m^2), randn(rng, 16m^2, 16p^2)
            plan = plan_fastmul(s, A, B; cutoff = 16)
            C = similar(A, size(A, 1), size(B, 2))
            run!(C, A, B, plan) = (fastmul!(C, A, B, plan); @allocated fastmul!(C, A, B, plan))
            @test run!(C, A, B, plan) == 0
            @test length(plan.programs) == 2
            @test norm(C - A * B) / (norm(A) * norm(B)) <= 4 * growth_factor(s.scheme)^2 * eps()
            @test occursin("\"sharing\": \"$(s.source)\"", sprint(save_record, plan))
        end
        # PLinOpt's programs for the 48 schemes: the same schemes as the .sms files.
        for (variant, adds) in ((:rational, 289), (:accurate, 256), (:accurate_261, 243))
            s = dps48(variant; program = :plinopt)
            @test s === dps48(variant; program = :plinopt)
            @test scheme_hash(s) == scheme_hash(dps48(variant))
            @test addition_count(s).total == addition_count(SchemeProgram(s, Float64)).total == adds
            A, B = rand(rng, -9:9, 19, 18) .// 1, rand(rng, -9:9, 18, 17) .// 1
            @test fastmul(A, B; scheme = s, cutoff = 1) == A * B
        end
        @test_throws ArgumentError dps48(:accurate; program = :other)
        @test_throws ArgumentError dps48(:nonexistent; program = :plinopt)
        # p2 is an integer scheme, so its program runs in Int; sw has halves.
        @test run_program(SchemeProgram(p2, Int), [1 2; 3 4], [5 6; 7 8]) == [19 22; 43 50]
        @test_throws ArgumentError SchemeProgram(sw, Int)
    end

    @testset "orientations and orient" begin
        data = joinpath(@__DIR__, "data", "perminov")
        fmt(x) = x isa ReducedScheme ? x.scheme.format : x.format
        perms((n, m, p)) = [(n, m, p), (m, p, n), (p, n, m), (p, m, n), (n, p, m), (m, n, p)]
        schemes = Any[BUILTINS; read_perminov(joinpath(data, "2x4x4_m26_ZT.json"));
                      read_perminov(joinpath(data, "2x3x7_m35_Q.json"));
                      kron(strassen(), classical_scheme(1, 2, 3));
                      read_perminov_reduced(joinpath(data, "3x3x3_m23_cr55_cn122_ZT_reduced.json"));
                      dps48(:accurate_261; program = :plinopt)]
        for s in schemes
            os = orientations(s)
            @test os[1] === s
            @test map(fmt, os) == perms(fmt(s))
            @test all(o -> isempty(verify(o)) && rank(o) == rank(s), os)
            @test all(o -> typeof(o) == typeof(s), os)
            @test orient(s, fmt(s)) === s
            for f in unique(perms(fmt(s)))
                @test fmt(orient(s, f)) == f
            end
            if s isa ReducedScheme
                # Transposition principle: a program with x additions, a inputs and q outputs
                # turned around costs x + q − a. A rotation turns the A and the C programs.
                (n, m, p), r = fmt(s), rank(s)
                abc(x) = (t = addition_count(x); (t.A, t.B, t.C))
                a, b, c = abc(s)
                @test abc(os[2]) == (b, c + n * p - r, a + r - n * m)
                @test abc(os[4]) == (b, a, c)
            end
        end
        # Of two orientations with the format, the one with fewer additions.
        s = read_perminov(joinpath(data, "2x3x7_m35_Q.json"))
        t = orient(s, (7, 2, 3))
        @test addition_count(t).total ==
              minimum(addition_count(o).total for o in orientations(s) if o.format == (7, 2, 3))
        @test occursin("orientation", t.name) && occursin("⟨7,2,3⟩", t.name)
        err = try orient(s, (2, 3, 6)); nothing catch e; e end
        @test err isa ArgumentError && occursin("⟨2,3,6⟩", err.msg) && occursin(s.name, err.msg)
        # A tall product with the scheme turned to its shape, exactly.
        rng = Xoshiro(20261228)
        A = Rational{BigInt}.(rand(rng, -9:9, 29, 9))
        B = Rational{BigInt}.(rand(rng, -9:9, 9, 13))
        for o in orientations(s)
            @test fastmul(A, B; scheme = o, cutoff = 1, maxdepth = 2) == A * B
        end
    end

    @testset "SchemeProgram: one level" begin
        perminov = [read_perminov(joinpath(@__DIR__, "data", "perminov", f))
                    for f in ("2x2x2_m7_ZT.json", "3x3x3_m23_c88_ZT.json",
                              "2x4x4_m26_ZT.json", "2x3x7_m35_Q.json")]
        schemes = [BUILTINS; perminov; kron(strassen(), classical_scheme(1, 2, 3))]
        rng = Xoshiro(20261208)
        for s in schemes
            n, m, p = s.format
            # Exact: rectangular blocks (3 × 2 times 2 × 4), so swapped operands would not
            # even conform.
            for cse in (false, true)
                prog = SchemeProgram(s, Rational{BigInt}; cse)
                A = Rational{BigInt}.(rand(rng, -9:9, 3n, 2m))
                B = Rational{BigInt}.(rand(rng, -9:9, 2m, 4p))
                @test run_program(prog, A, B) == A * B
                @test rank(prog) == rank(s)
                # The program computes the scheme's bilinear map: on every pair of
                # elementary matrices (1 × 1 blocks) it gives E_ij E_kl exactly. This checks
                # that sharing did not change the map.
                E(r, c, i) = (X = zeros(Rational{BigInt}, r, c); X[i] = 1; X)
                @test all(run_program(prog, E(n, m, i), E(m, p, j)) == E(n, m, i) * E(m, p, j)
                          for i in 1:n*m, j in 1:m*p)
                # Float64, one level on 64 × 64 blocks. The normwise error is O(γ ε) with γ
                # the growth factor (at most 40 for these schemes, about 1200 for the Q
                # scheme, whose coefficients also round); 4γ ε leaves room for the BLAS leaf
                # error. Sharing reorders additions but does not change γ.
                pf = SchemeProgram(s, Float64; cse)
                Af, Bf = rand(rng, 64n, 64m), rand(rng, 64m, 64p)
                err = norm(run_program(pf, Af, Bf) - Af * Bf) / (norm(Af) * norm(Bf))
                @test err <= 4 * growth_factor(s) * eps()
            end
            # Without sharing the program does the scheme's naive additions; sharing never
            # adds any.
            naive = addition_count(s)
            @test addition_count(SchemeProgram(s, Float64; cse = false)) ==
                  (A = naive.A, B = naive.B, C = naive.C, total = naive.total)
            @test addition_count(SchemeProgram(s, Float64)).total <= naive.total
        end
        # Sharing: Strassen–Winograd takes its 15 additions; Strassen has nothing to share.
        @test addition_count(SchemeProgram(strassen_winograd(), Float64)) ==
              (A = 4, B = 4, C = 7, total = 15)
        @test addition_count(SchemeProgram(strassen(), Float64)).total == 18
        # Pair keys are normalised up to a common factor, and integer schemes keep integer
        # coefficients: 2x + 4y and -x - 2y share t = x + 2y.
        temps, rows = BilinearSchemes._cse([[1 => 2, 2 => 4], [1 => -1, 2 => -2, 3 => 1]], 3)
        @test temps == [[1 => 1, 2 => 2]]
        @test rows == [[4 => 2], [3 => 1, 4 => -1]]
        # Integer element types: integer schemes run in Int; non-integer coefficients refused.
        prog = SchemeProgram(strassen_winograd(), Int)
        A, B = rand(rng, -9:9, 6, 6), rand(rng, -9:9, 6, 6)
        @test run_program(prog, A, B) == A * B
        @test eltype(run_program(prog, A, B)) == Int
        @test_throws ArgumentError SchemeProgram(dps48(:rational), Int)
        # Unverified schemes are refused.
        bad = strassen()
        bad.U[1, 1] += 1
        @test_throws ArgumentError SchemeProgram(bad, Float64)
        # Structure: the classical scheme needs no combinations and no slots; a single-block
        # operand is used in place.
        pc = SchemeProgram(classical_scheme(2, 2, 2), Float64)
        @test pc.nslots == (0, 0, 0)
        @test all(op -> op isa BilinearSchemes.MultiplyOp, pc.ops)
        @test_throws DimensionMismatch run_program(pc, rand(3, 4), rand(4, 4))
        # With preallocated slots one level allocates nothing (measured inside a function so
        # that test-scope globals do not add dispatch allocations).
        measure(f, args...) = (f(args...); @allocated f(args...))
        for s in (strassen(), strassen_winograd(), dps48(:accurate), classical_scheme(2, 2, 2)),
                cse in (false, true)
            pf = SchemeProgram(s, Float64; cse)
            n = s.format[1]
            A, B, C = rand(16n, 16n), rand(16n, 16n), zeros(16n, 16n)
            slots = Tuple([zeros(16, 16) for _ in 1:pf.nslots[i]] for i in 1:3)
            @test measure(run_program!, C, A, B, pf, slots) == 0
            @test C ≈ A * B
        end
    end
    @testset "SchemeProgram: coefficients are combined exactly" begin
        # The same scheme with U and V scaled by r and W by 1/r²: still valid, and every
        # coefficient of the program is representable although products of the scheme's own
        # coefficients are not.
        rescaled(s, r) = BilinearScheme("rescaled", s.format, s.U .* r, s.V .* r, s.W .// r^2)
        X, Y = Float32[1 2; 3 4], Float32[5 6; 7 8]       # every sum and product is exact
        for s in (classical_scheme(2, 2, 2), strassen(), strassen_winograd()), cse in (false, true),
                r in (big(2)^64, big(2)^100, 1 // big(2)^64)
            t = rescaled(s, r)
            @test isvalid_scheme(t)
            @test run_program(SchemeProgram(t, Float32; cse), X, Y) == X * Y
            @test run_program(SchemeProgram(t, ComplexF32; cse), X, Y) == X * Y
        end
        # Products of Int coefficients do not overflow either.
        c = classical_scheme(2, 2, 2)
        t = BilinearScheme{Rational{Int}}("rescaled", c.format, c.U .* 2^40, c.V .// 2^40, c.W)
        t.V .*= 2^40; t.U .//= 2^40
        @test run_program(SchemeProgram(t, Float64), Float64.(X), Float64.(Y)) == X * Y
        # A coefficient that the element type cannot hold is an error, not Inf or zero: one
        # column of U holds both 1 and 2^200 (a change of basis of A's columns, undone in V).
        big200 = big(2)^200
        U, V = BigInt.(c.U), BigInt.(c.V)
        P, Pinv = BigInt[1 big200; 0 1], BigInt[1 -big200; 0 1]
        for q in axes(U, 2)
            U[:, q] = vec(reshape(U[:, q], 2, 2) * transpose(P))
            V[:, q] = vec(transpose(Pinv) * reshape(V[:, q], 2, 2))
        end
        wide = BilinearScheme("wide", c.format, U, V, BigInt.(c.W))
        @test isvalid_scheme(wide)
        @test_throws ArgumentError SchemeProgram(wide, Float32)
        @test_throws ArgumentError SchemeProgram(wide, Int)
        @test SchemeProgram(wide, Float64) isa SchemeProgram{Float64}
    end
    @testset "run_program! checks its arguments" begin
        prog = SchemeProgram(strassen_winograd(), Float64)
        slots(a, k, b) = ([zeros(a, k) for _ in 1:prog.nslots[1]], [zeros(k, b) for _ in 1:prog.nslots[2]],
                          [zeros(a, b) for _ in 1:prog.nslots[3]])
        A, B = rand(4, 6), rand(6, 8)
        @test run_program!(fill(NaN, 4, 8), A, B, prog, slots(2, 3, 4)) ≈ A * B
        C = fill(-1.0, 3, 3)
        @test_throws DimensionMismatch run_program!(C, ones(3, 3), ones(3, 3), prog, slots(1, 1, 1))
        @test all(==(-1), C)
        @test_throws DimensionMismatch run_program!(zeros(4, 6), A, B, prog, slots(2, 3, 4))
        @test_throws DimensionMismatch run_program!(zeros(4, 8), A, rand(4, 8), prog, slots(2, 3, 4))
        @test_throws DimensionMismatch run_program!(zeros(4, 8), A, B, prog, slots(2, 3, 5))
        @test_throws DimensionMismatch run_program!(zeros(4, 8), A, B, prog, slots(3, 3, 4))
        s = slots(2, 3, 4)
        @test_throws DimensionMismatch run_program!(zeros(4, 8), A, B, prog, (s[1], s[2], s[3][1:end-1]))
        S = rand(4, 4)
        @test_throws ArgumentError run_program!(S, S, rand(4, 4), prog, slots(2, 2, 2))
        @test_throws ArgumentError run_program!(S, rand(4, 4), view(S, :, :), prog, slots(2, 2, 2))
        # α = 0 does not read A or B.
        @test run_program!(ones(4, 8), fill(NaN, 4, 6), B, prog, slots(2, 3, 4), 0, 2) == fill(2.0, 4, 8)
    end
    @testset "fastmul: recursive driver" begin
        perminov = [read_perminov(joinpath(@__DIR__, "data", "perminov", f))
                    for f in ("3x3x3_m23_c88_ZT.json", "2x4x4_m26_ZT.json", "2x3x7_m35_Q.json")]
        rng = Xoshiro(20261209)
        # Exact: every scheme, sizes that do not divide (peeling at every level), rectangular,
        # depths 1 to 3, with and without sharing.
        schemes = Any[BUILTINS; perminov; kron(strassen(), classical_scheme(1, 2, 3));
                      [[dps48(:rational), strassen_winograd()]]]
        for s in schemes, cse in (false, true)
            A = Rational{BigInt}.(rand(rng, -9:9, 29, 31))
            B = Rational{BigInt}.(rand(rng, -9:9, 31, 30))
            for d in 1:3
                plan = plan_fastmul(s, A, B; cutoff = 1, maxdepth = d, cse)
                @test 1 <= length(plan.programs) <= d
                @test fastmul(A, B, plan) == A * B
            end
        end
        # Divisible sizes: the same as the reference evaluator.
        A = Rational{BigInt}.(rand(rng, -9:9, 16, 16))
        B = Rational{BigInt}.(rand(rng, -9:9, 16, 16))
        @test fastmul(A, B; scheme = strassen(), cutoff = 1, maxdepth = 3) ==
              evaluate(strassen(), A, B; depth = 3)
        # α and β, as in mul!.
        C0 = Rational{BigInt}.(rand(rng, -9:9, 16, 16))
        C = copy(C0)
        fastmul!(C, A, B, 3 // 2, -2; cutoff = 1)
        @test C == -2 * C0 + 3 // 2 * A * B
        C = fill(Rational{BigInt}(1 // 0), 16, 16)       # β = 0 never reads C
        @test fastmul!(C, A, B; cutoff = 1) == A * B
        # Inputs that are not `Matrix`: a transpose and a strided view.
        At = transpose(A)
        Bv = view(Rational{BigInt}.(rand(rng, -9:9, 20, 20)), 2:17, 3:2:19)
        @test fastmul(At, Bv; cutoff = 1) == At * Bv
        # Integers: integer schemes stay in Int; others are refused.
        Ai, Bi = rand(rng, -9:9, 21, 22), rand(rng, -9:9, 22, 23)
        @test fastmul(Ai, Bi; cutoff = 2) == Ai * Bi
        @test eltype(fastmul(Ai, Bi; cutoff = 2)) == Int
        @test_throws ArgumentError fastmul(rand(1:9, 8, 8), rand(1:9, 8, 8);
                                           scheme = dps48(:rational), cutoff = 1)
        # No level when the blocks would fall below the cut-off: plain mul!.
        @test isempty(plan_fastmul(strassen(), Float64, 100, 100, 100; cutoff = 51).programs)
        @test length(plan_fastmul(strassen(), Float64, 100, 100, 100; cutoff = 50).programs) == 1
        @test isempty(plan_fastmul(strassen(), Float64, 100, 100, 100; maxdepth = 0).programs)
        # Floating point, several element types, depth 3 on 72 × 72 (peeling at 9 × 9). The
        # normwise error bound grows like γ^ℓ for ℓ levels [Dumas2026], with γ the growth
        # factor (≈ 12 for Strassen–Winograd); 4 γ^ℓ ε also covers the leaf products.
        γ = growth_factor(strassen_winograd())
        for T in (Float32, Float64, ComplexF64, BigFloat)
            A, B = randn(rng, T, 72, 72), randn(rng, T, 72, 72)
            plan = plan_fastmul(strassen_winograd(), A, B; cutoff = 9)
            @test length(plan.programs) == 3
            C = fastmul(A, B, plan)
            @test eltype(C) == T
            @test norm(C - A * B) / (norm(A) * norm(B)) <= 4 * γ^3 * eps(real(T))
        end
        # With a plan, no allocations (Float64 with BLAS leaves, with peeling).
        measure(f, args...) = (f(args...); @allocated f(args...))
        for s in (strassen_winograd(), dps48(:accurate), [dps48(:accurate), strassen()]),
                cse in (false, true)
            A, B, C = rand(rng, 203, 211), rand(rng, 211, 197), zeros(203, 197)
            plan = plan_fastmul(s, A, B; cutoff = 16, cse)
            @test !isempty(plan.programs)
            @test measure(fastmul!, C, A, B, plan) == 0
            @test C ≈ A * B
        end
        # Threaded block additions: the first-level blocks (about 257 × 256 for the 4 × 4
        # schemes) are above the threshold; the result equals the unthreaded one bit for bit
        # (each column is computed the same way), for α and β too. Tasks are spawned whether
        # or not Julia has several threads.
        for s in (strassen_winograd(), dps48(:accurate_261), [dps48(:accurate), strassen()]),
                T in (Float64, ComplexF32)
            A, B, C0 = randn(rng, T, 1031, 1021), randn(rng, T, 1021, 1033), randn(rng, T, 1031, 1033)
            p1 = plan_fastmul(s, A, B; cutoff = 128, threads = 1)
            p4 = plan_fastmul(s, A, B; cutoff = 128, threads = 4)
            @test p4.threads == 4 && p1.threads == 1
            @test all(v -> BilinearSchemes._ntasks(v[1], p4.threads) > 1, p4.slots[1])
            @test fastmul(A, B, p4) == fastmul(A, B, p1)
            C1, C4 = copy(C0), copy(C0)
            @test fastmul!(C4, A, B, p4, 2, 3) == fastmul!(C1, A, B, p1, 2, 3)
        end
        @test plan_fastmul(strassen(), Float64, 8, 8, 8).threads == 1    # opt-in
        @test_throws ArgumentError plan_fastmul(strassen(), Float64, 8, 8, 8; threads = 0)
        # A ⟨1,1,1⟩ scheme never shrinks the problem: an error, not an endless planning loop
        # (found in review, 2026-12-10), also as the last of a list.
        @test_throws ArgumentError plan_fastmul(classical_scheme(1, 1, 1), Float64, 64, 64, 64; cutoff = 8)
        @test_throws ArgumentError plan_fastmul([strassen(), classical_scheme(1, 1, 1)], Float64, 64, 64, 64; cutoff = 8)
        @test isempty(plan_fastmul(classical_scheme(1, 1, 1), Float64, 4, 4, 4; cutoff = 8).programs)   # below the cut-off: fine
        # Small blocks are never threaded (and so allocate nothing, see above).
        @test BilinearSchemes._ntasks(zeros(100, 100), 8) == 1
        # Workspace: as many elements as the slots of every level hold.
        plan = plan_fastmul(strassen_winograd(), Float64, 64, 64, 64; cutoff = 16, cse = false)
        @test workspace_length(plan) == 3 * 32^2 + 3 * 16^2
        # α = 0 reads neither A nor B (their combinations could overflow, and 0 * Inf is NaN);
        # β = 0 still never reads C.
        for A in (fill(floatmax(), 5, 5), fill(NaN, 5, 5)), scaling in (:none, :both)
            B = fill(0.25, 5, 5)
            @test fastmul!(ones(5, 5), A, B, 0.0, 1.0; cutoff = 1, scaling) == ones(5, 5)
            @test fastmul!(ones(5, 5), A, B, 0, 3; cutoff = 1, scaling) == fill(3.0, 5, 5)
            @test fastmul!(fill(NaN, 5, 5), A, B, 0, 0; cutoff = 1, scaling) == zeros(5, 5)
        end
        @test_throws ArgumentError fastmul!(ones(5, 5), ones(5, 5), ones(5, 5), 0; scaling = :rows)
        # Views that BLAS cannot take: rows skipped, or columns in reverse order; as A, B and
        # C, with and without recursion levels. Entries are small integers: exact.
        for cutoff in (1, 100)
            X, Y = Float64.(rand(rng, -9:9, 14, 7)), Float64.(rand(rng, -9:9, 7, 14))
            A, B = view(X, 1:2:14, :), view(Y, :, 14:-2:1)
            @test fastmul(A, B; cutoff) == Matrix(A) * Matrix(B)
            @test fastmul(view(X, 7:-1:1, 7:-1:1), A; cutoff) == X[7:-1:1, 7:-1:1] * Matrix(A)
            Z = fill(-1.0, 14, 7)
            fastmul!(view(Z, 1:2:14, :), A, B; cutoff)
            @test Z[1:2:14, :] == Matrix(A) * Matrix(B)
            @test all(==(-1), Z[2:2:14, :])
        end
        # Errors.
        A, B = rand(8, 8), rand(8, 8)
        plan = plan_fastmul(strassen(), A, B; cutoff = 2)
        @test_throws DimensionMismatch fastmul!(zeros(8, 8), A, rand(8, 9), plan)
        @test_throws DimensionMismatch fastmul!(zeros(8, 9), A, B)
        @test_throws ArgumentError fastmul!(zeros(Float32, 8, 8), A, B, plan)
        @test_throws ArgumentError fastmul!(A, A, B)
        @test_throws ArgumentError plan_fastmul(SchemeProgram(strassen(), Float32), A, B;
                                                cutoff = 2)
        @test_throws DimensionMismatch plan_fastmul(strassen(), ones(3, 3), ones(2, 3))
        @test_throws DimensionMismatch plan_fastmul(:auto, ones(3, 3), ones(2, 3))
        @test_throws ArgumentError plan_fastmul(BilinearScheme[], A, B)
        @test_throws ArgumentError plan_fastmul(strassen(), A, B; cutoff = 0)
    end
    @testset "fastmul on GPU-style arrays (JLArrays, separate process)" begin
        # In its own process: on Julia 1.10, loading GPUArrays makes BLAS.gemm! on views
        # allocate 64 bytes per call (not on 1.13), which would break the zero-allocation
        # tests above. The tests themselves are in gpuarrays.jl.
        cmd = `$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project()) $(joinpath(@__DIR__, "gpuarrays.jl"))`
        @test success(pipeline(cmd; stdout, stderr))
    end
    @testset "AbstractAlgebra and Nemo matrices (extension, separate process)" begin
        # In its own process for the same reason as the GPU tests: loading Nemo must not
        # change the allocation tests above. The tests are in abstractalgebra.jl.
        cmd = `$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project()) $(joinpath(@__DIR__, "abstractalgebra.jl"))`
        @test success(pipeline(cmd; stdout, stderr))
    end
    @testset "read_perminov" begin
        datadir = joinpath(@__DIR__, "data", "perminov")
        # Catalogue files (see test/data/perminov/SOURCES.md): format and rank from the name.
        for (file, fmt, r) in (("2x2x2_m7_ZT.json", (2, 2, 2), 7),
                               ("3x3x3_m23_c88_ZT.json", (3, 3, 3), 23),
                               ("2x4x4_m26_ZT.json", (2, 4, 4), 26),
                               ("2x3x7_m35_Q.json", (2, 3, 7), 35))
            s = read_perminov(joinpath(datadir, file))
            @test s.format == fmt && rank(s) == r && isvalid_scheme(s)
        end
        q = read_perminov(joinpath(datadir, "2x3x7_m35_Q.json"))
        @test q.name == "2x3x7_m35_Q"
        @test sort(unique(denominator.([q.U; q.V; q.W]))) == [1, 3, 5, 7, 9, 17, 51]
        @test eltype(read_perminov(joinpath(datadir, "2x2x2_m7_ZT.json"); T = Int).U) == Int
        @test_throws InexactError read_perminov(joinpath(datadir, "2x3x7_m35_Q.json"); T = Int)

        # Round trip: write a scheme in the catalogue's convention (u, v row-major in A, B;
        # w row-major in Cᵀ) and read it back. Writing u, v column-major, or w row-major in
        # C, must fail verification, for square and rectangular formats.
        function write_perminov(path, S; wrong_uv = false, wrong_w = false, z2 = false,
                                extra = "")
            n, m, p = S.format
            rowmajor(X, s, a, b) = [X[(t-1)%b*a+(t-1)÷b+1, s] for t in 1:a*b]
            u = [wrong_uv ? S.U[:, s] : rowmajor(S.U, s, n, m) for s in 1:rank(S)]
            v = [wrong_uv ? S.V[:, s] : rowmajor(S.V, s, m, p) for s in 1:rank(S)]
            w = [wrong_w ? rowmajor(S.W, s, n, p) : S.W[:, s] for s in 1:rank(S)]
            js(x) = "[" * join(string.(x), ", ") * "]"
            open(path, "w") do io
                print(io, "{\"n\": ", js(collect(S.format)), ", \"m\": ", rank(S),
                      ", \"z2\": ", z2, extra, ", \"u\": ", js(js.(u)),
                      ", \"v\": ", js(js.(v)), ", \"w\": ", js(js.(w)), "}")
            end
            return path
        end
        dir = mktempdir()
        for S in (strassen(), strassen_winograd(), classical_scheme(2, 3, 4))
            t = read_perminov(write_perminov(joinpath(dir, "ok.json"), S))
            @test (t.U, t.V, t.W) == (S.U, S.V, S.W)
            for (a, b) in ((true, false), (false, true), (true, true))
                f = write_perminov(joinpath(dir, "bad.json"), S; wrong_uv = a, wrong_w = b)
                @test_throws ArgumentError read_perminov(f)
            end
        end
        # Rational coefficients written as strings "a/b".
        f = joinpath(dir, "half.json")
        open(f, "w") do io
            # ⟨1,1,1⟩: c = (2a)(b/2).
            print(io, """{"n": [1, 1, 1], "m": 1, "u": [[2]], "v": [["1/2"]], "w": [[1]]}""")
        end
        @test read_perminov(f).V == fill(1 // 2, 1, 1)
        # Refused inputs: GF(2), reduced format, missing field, wrong row length.
        @test_throws ArgumentError read_perminov(
            write_perminov(joinpath(dir, "z2.json"), strassen(); z2 = true))
        @test_throws ArgumentError read_perminov(
            write_perminov(joinpath(dir, "red.json"), strassen(); extra = ", \"u_fresh\": []"))
        open(f, "w") do io
            print(io, """{"n": [1, 1, 1], "m": 1, "u": [[1]], "v": [[1]]}""")
        end
        @test_throws ArgumentError read_perminov(f)
        open(f, "w") do io
            print(io, """{"n": [1, 1, 1], "m": 1, "u": [[1, 0]], "v": [[1]], "w": [[1]]}""")
        end
        @test_throws DimensionMismatch read_perminov(f)
    end
    @testset "Perminov catalogue: index and downloads" begin
        FMM = BilinearSchemes
        # The shipped index: a pinned commit, sorted entries, the classical small formats.
        commit = perminov_commit()
        @test occursin(r"^[0-9a-f]{40}$", commit)
        all_entries = perminov_index()
        @test length(all_entries) > 2000
        @test issorted(all_entries, by = e -> (e.format, e.rank, e.ring, e.bytes, e.sha1, e.path))
        @test all(e -> e.rank > 0 && e.bytes > 0 && length(e.sha1) == 40, all_entries)
        @test any(e -> e.format == (2, 2, 2) && e.rank == 7, all_entries)
        zt = perminov_index(ring = :ZT)
        @test !isempty(zt) && all(e -> e.ring == :ZT, zt)
        @test all(e -> e.ring in (:ZT, :Z), perminov_index(ring = :Z))
        @test all(e -> e.rank <= 30, perminov_index(maxrank = 30))
        @test isempty(perminov_index(format = (1, 1, 1)))
        @test_throws ArgumentError perminov_index(ring = :R)
        # Git's blob hash (checked against `git hash-object` for "hello\n").
        @test FMM._git_blob_sha1(Vector{UInt8}("hello\n")) == "ce013625030ba8dba906f756967f9e9ca394464a"

        # Downloads, offline: a file:// mirror of the test files, with an index made for it.
        saved = FMM._INDEX[]
        mktempdir() do dir
            mirror, cache = joinpath(dir, "mirror"), joinpath(dir, "cache")
            names = ["2x2x2_m7_ZT.json", "3x3x3_m23_c88_ZT.json", "2x4x4_m26_ZT.json",
                     "2x3x7_m35_Q.json"]
            lines = String[]
            for f in names
                data = read(joinpath(@__DIR__, "data", "perminov", f))
                m = match(r"^(\d+)x(\d+)x(\d+)_m(\d+).*_(ZT|Z|Q)\.json$", f)
                path = "schemes/test/$f"
                mkpath(joinpath(mirror, "schemes", "test"))
                write(joinpath(mirror, "schemes", "test", f), data)
                push!(lines, join((m[1], m[2], m[3], m[4], m[5], length(data),
                                   FMM._git_blob_sha1(data), path), '\t'))
            end
            # A ⟨2,2,2⟩ entry of rank 8 that is never downloaded (the rank-7 one is better),
            # and a ⟨3,3,3⟩ entry whose file is missing from the mirror.
            push!(lines, join(("2", "2", "2", "8", "ZT", "1", "0"^40, "schemes/test/none.json"), '\t'))
            push!(lines, join(("4", "4", "4", "49", "ZT", "1", "0"^40, "schemes/test/missing.json"), '\t'))
            idx = joinpath(dir, "index.tsv")
            write(idx, "# commit $("ab"^20)\n" * join(lines, '\n') * "\n")
            FMM._INDEX[] = FMM._read_index(idx)
            m_ = replace(mirror, '\\' => '/')
            url = "file://" * (startswith(m_, "/") ? m_ : "/" * m_)   # file:///C:/… on Windows
            withenv("FMM_PERMINOV_URL" => url, "FMM_PERMINOV_CACHE" => cache) do
                e = only(perminov_index(format = (3, 3, 3)))
                @test perminov_path(e; download = false) === nothing
                s = perminov_scheme(3, 3, 3)
                @test s.format == (3, 3, 3) && rank(s) == 23 && isvalid_scheme(s)
                local_path = perminov_path(e; download = false)
                @test local_path == joinpath(cache, "ab"^20, "schemes", "test", "3x3x3_m23_c88_ZT.json")
                @test isfile(local_path)
                # From the cache: works with the mirror gone.
                rm(joinpath(mirror, "schemes", "test", "3x3x3_m23_c88_ZT.json"))
                @test rank(perminov_scheme(3, 3, 3)) == 23
                # Smallest rank wins; ring restricts.
                @test rank(perminov_scheme(2, 2, 2)) == 7
                @test rank(perminov_scheme(2, 3, 7; ring = :Q)) == 35
                @test_throws ArgumentError perminov_scheme(2, 3, 7; ring = :Z)
                @test_throws ArgumentError perminov_scheme(2, 2, 2; rank = 6)
                @test_throws ArgumentError perminov_scheme(7, 7, 7)
                # Type of the coefficients is passed on.
                @test eltype(perminov_scheme(2, 4, 4; T = Rational{BigInt}).U) == Rational{BigInt}
                # A missing file: an error, nothing cached, no temporary files left.
                @test_throws ErrorException perminov_scheme(4, 4, 4)
                cachedir = joinpath(cache, "ab"^20, "schemes", "test")
                @test !isfile(joinpath(cachedir, "missing.json"))
                # A file that does not match its hash: an error, and nothing cached.
                write(joinpath(mirror, "schemes", "test", "2x4x4_m26_ZT.json"), "{}")
                rm(joinpath(cachedir, "2x4x4_m26_ZT.json"))
                @test_throws ErrorException perminov_scheme(2, 4, 4)
                @test !isfile(joinpath(cachedir, "2x4x4_m26_ZT.json"))
                @test sort(readdir(cachedir)) ==
                      ["2x2x2_m7_ZT.json", "2x3x7_m35_Q.json", "3x3x3_m23_c88_ZT.json"]
            end
        end
        FMM._INDEX[] = saved
        # With the override set, the scratch space is not created.
        mktempdir() do dir
            Base.require(BilinearSchemes, :Scratch).with_scratch_directory(dir) do
                withenv("FMM_PERMINOV_CACHE" => "elsewhere") do
                    @test BilinearSchemes._catalogue_cache() == "elsewhere"
                end
            end
            @test isempty(readdir(dir))
        end
        # Real downloads only on request (network).
        if get(ENV, "FMM_NETWORK_TESTS", "") == "1"
            mktempdir() do cache
                withenv("FMM_PERMINOV_CACHE" => cache) do
                    s = perminov_scheme(3, 3, 3; ring = :ZT)
                    @test rank(s) == 23 && isvalid_scheme(s)
                end
            end
        end
    end
    @testset "scaling" begin
        rng = Xoshiro(20261217)
        n = 150
        logu(k) = 10 .^ (k .* (2 .* rand(rng, n) .- 1))
        # Badly scaled: rows, columns and the inner dimension in 10^±3.
        A = logu(3) .* randn(rng, n, n) .* logu(3)'
        B = logu(3) .* randn(rng, n, n) .* logu(3)'
        C = Float64.(big.(A) * big.(B))
        W = abs.(A) * abs.(B)
        cw(X) = maximum(abs.(X .- C) ./ W) / eps()
        errs = Dict(sc => cw(fastmul(A, B; scaling = sc, cutoff = 16))
                    for sc in (:none, :outside, :inside, :both))
        # Measured (this seed): none 1.1e12, outside 960, both 144 eps; bounds leave a factor of ≥ 70.
        @test errs[:none] > 1e8
        @test errs[:both] < 1e4
        @test errs[:outside] < errs[:none]
        # Scaling by powers of 2 is exact: on well-scaled exact-in-binary data, with a
        # scheme of integer coefficients and entries small enough that every sum is exact,
        # every mode gives the exact product.
        Ai = Float64.(rand(rng, -8:8, 64, 48)); Bi = Float64.(rand(rng, -8:8, 48, 40))
        for sc in (:outside, :inside, :both)
            @test fastmul(Ai, Bi; scaling = sc, cutoff = 4) == Ai * Bi
            # α, β and the plan form; β = 0 never reads C.
            C0 = rand(rng, -4:4, 64, 40) .* 1.0
            Cs = fill(NaN, 64, 40)
            plan = plan_fastmul(strassen_winograd(), Ai, Bi; cutoff = 4)
            @test fastmul!(Cs, Ai, Bi, plan, 2.0; scaling = sc) == 2 .* (Ai * Bi)
            Cs = copy(C0)
            @test fastmul!(Cs, Ai, Bi, plan, 2.0, 0.5; scaling = sc) == 0.5 .* C0 .+ 2 .* (Ai * Bi)
        end
        # Complex, Float32 and zero rows/columns (scale 1, no NaN).
        Az = randn(rng, ComplexF32, 40, 30); Az[3, :] .= 0; Bz = randn(rng, ComplexF32, 30, 20); Bz[:, 5] .= 0
        @test fastmul(Az, Bz; scaling = :both, cutoff = 4) ≈ Az * Bz rtol = 100 * eps(Float32)
        @test all(isfinite, fastmul(zeros(8, 8), zeros(8, 8); scaling = :both, cutoff = 2))
        # Scaling back does not overflow or underflow on the way to a representable result:
        # α 2^a 2^b with exponents (α, a, b) whose partial products leave the range.
        for T in (Float32, Float64, ComplexF64), sc in (:outside, :both), β in (0, 1)
            R = real(T)
            e = exponent(floatmax(R)) - 1      # 1022 for Float64
            for (k, a, b) in ((2, e, -e), (2, -e, e), (-10, e, 8), (-e, e, 8), (e, -e, -8),
                              (e, -e, 1), (e, 1, -e), (-e, 1, e))
                α = T(ldexp(one(R), k))
                X = fill(T(ldexp(one(R), a)), 1, 1); Y = fill(T(ldexp(one(R), b)), 1, 1)
                @test fastmul!(zeros(T, 1, 1), X, Y, α, β; scaling = sc)[1] == ldexp(one(R), k + a + b)
            end
        end
        # Complex α whose parts differ by more than the range of the type: neither is lost.
        for (T, s, l) in ((ComplexF64, 1e-305, 1e20), (ComplexF32, 1f-36, 1f10)),
            α in (complex(s, l), complex(l, s), complex(-s, l)), sc in (:outside, :inside, :both)
            X, Y = fill(T(2), 1, 1), fill(T(4), 1, 1)
            @test fastmul!(fill(T(NaN), 1, 1), X, Y, α; scaling = sc)[1] == 8α
            @test fastmul!(fill(T(im), 1, 1), X, Y, α, 1; scaling = sc)[1] == 8α + im
            @test fastmul!(zeros(T, 1, 1), im * X, Y, α; scaling = sc)[1] == 8α * im
        end
        # α that is not a power of 2, zero, or near the largest finite number.
        for α in (3.7, -0.3, 0.0, floatmax())
            @test fastmul!(zeros(1, 1), fill(1.0, 1, 1), fill(1.0, 1, 1), α; scaling = :outside)[1] == α
        end
        # Entries near the largest finite number: the scale factors stay finite.
        for T in (Float32, Float64), x in (floatmax(T), T(3) * ldexp(one(T), exponent(floatmax(T)) - 1)),
            sc in (:outside, :inside, :both)
            X = fill(x, 1, 1); H = fill(T(0.5), 1, 1)
            @test fastmul(X, H; scaling = sc)[1] == x / 2
            @test fastmul(H, X; scaling = sc)[1] == x / 2
        end
        # Underflow caused by the scaling itself, of an entry (first case) or of a product of
        # two entries (second), must not lose a representable result.
        for T in (Float32, Float64, ComplexF64), sc in (:outside, :inside, :both), β in (0, 1)
            R = real(T)
            h = R === Float32 ? 70 : 600
            x, y = T(ldexp(one(R), h)), T(ldexp(one(R), -h))
            A1, B1 = [x y], reshape([zero(T), x], 2, 1)
            @test fastmul!(fill(T(β), 1, 1), A1, B1, 1, β; scaling = sc)[1] == 1 + β
            # Rows and columns with largest entry 2^g, and one product 2^(g/4) * 2^(-3g/4)...
            g = R === Float32 ? 60 : 500
            u, v = T(ldexp(one(R), g)), T(ldexp(one(R), -g ÷ 4))
            A2, B2 = [u v zero(T)], reshape([zero(T), v, u], 3, 1)
            @test fastmul!(fill(T(β), 1, 1), A2, B2, 1, β; scaling = sc)[1] ≈ v * v + β
        end
        # Tiny entries that do not matter do not switch the fast scheme off: the result is
        # the scaled fast product, not that of mul!.
        let A = 4 .* randn(rng, 64, 64), B = 4 .* randn(rng, 64, 64)
            A[5, 7] = 1e-300; B[7, 9] = 1e-300
            As, Bs, r, c, exact = BilinearSchemes._scaled_inputs(A, B, Float64, :outside)
            @test exact && BilinearSchemes._products_underflow(As, Bs, r, c, 1.0)
            P = fastmul(As, Bs; cutoff = 8)
            @test !BilinearSchemes._underflow_matters(P, As, Bs)
            @test fastmul(A, B; cutoff = 8, scaling = :outside) == r .* P .* c
        end
        # Empty inner dimension.
        @test fastmul(zeros(3, 0), zeros(0, 2); scaling = :both) == zeros(3, 2)
        @test_throws ArgumentError fastmul(Ai, Bi; scaling = :rows)
        @test_throws ArgumentError fastmul([1 2; 3 4], [1 0; 0 1]; scaling = :both, cutoff = 1)
    end
    @testset "records" begin
        J = BilinearSchemes.JSON
        # The documented text, built here independently.
        s = strassen()
        text = "2,2,2\n" * join(join(("$x/1" for x in col), ' ') * "\n" for X in (s.U, s.V, s.W) for col in eachcol(X))
        @test scheme_hash(s) == bytes2hex(BilinearSchemes.SHA.sha256(text))
        r = BilinearScheme("other", (2, 2, 2), big.(s.U) .// 1, big.(s.V) .// 1, big.(s.W) .// 1)
        @test scheme_hash(r) == scheme_hash(s)
        @test allunique(scheme_hash.([s, strassen_winograd(), classical_scheme(2, 2, 2),
                                      dps48(:rational), dps48(:accurate_261)]))
        plan = plan_fastmul([dps48(:accurate_261), strassen_winograd()], Float32, 100, 90, 80; cutoff = 5)
        read(p; kw...) = J.parse(sprint(io -> save_record(io, p; kw...)))
        d = read(plan; times = [0.5, 0.25], mul_times = 1, error = 2.5, scaling = :both,
                 model = CostModel([64], [1e10], 1e-9), label = "a \"label\" – é")
        @test d["record"] == "BilinearSchemes.jl" && d["record_version"] == 1
        @test d["label"] == "a \"label\" – é"
        @test d["versions"]["julia"] == string(VERSION)
        @test d["versions"]["package"] == string(pkgversion(BilinearSchemes))
        @test d["machine"]["blas_threads"] == BLAS.get_num_threads()
        @test d["problem"] == Dict("M" => 100, "K" => 90, "N" => 80, "eltype" => "Float32")
        l = d["plan"]["levels"]
        @test [x["scheme"] for x in l] == [p.name for p in plan.programs]
        @test l[1]["sha256"] == scheme_hash(dps48(:accurate_261)) && l[2]["sha256"] == scheme_hash(strassen_winograd())
        @test l[1]["rank"] == 48 && l[2]["rank"] == 7 && l[1]["format"] == [4, 4, 4]
        @test l[1]["problem"] == [100, 90, 80] && l[2]["problem"] == [25, 22, 20]
        @test l[2]["additions"] == 15 && l[2]["sharing"] == "greedy"
        @test d["plan"]["leaf"] == [25, 22, 20] .÷ 2^(length(l) - 1)
        @test d["plan"]["workspace"] == workspace_length(plan)
        @test d["plan"]["array"] == "Array" && d["plan"]["scaling"] == "both"
        @test d["model"] == Dict("sizes" => [64], "rates" => [1e10], "addtime" => 1e-9)
        @test d["results"] == Dict("times" => [0.5, 0.25], "mul_times" => [1.0], "error" => 2.5)
        # Without levels (mul!), without sharing, nothing measured.
        d = read(plan_fastmul(strassen(), Float64, 8, 8, 8))
        @test isempty(d["plan"]["levels"]) && d["plan"]["leaf"] == [8, 8, 8]
        @test d["model"] === nothing && d["label"] === nothing && all(isnothing, values(d["results"]))
        @test read(plan_fastmul(strassen(), Float64, 8, 8, 8; cutoff = 4, cse = false))["plan"]["levels"][1]["sharing"] == "none"
        # No user name, host name or path.
        txt = sprint(io -> save_record(io, plan))
        @test !occursin(homedir(), txt) && !occursin(gethostname(), txt)
        @test !any(l -> isabspath(l.libname) && occursin(l.libname, txt), BLAS.get_config().loaded_libs)
        @test !any(b -> occursin('/', b) || occursin('\\', b), J.parse(txt)["machine"]["blas"])
        mktempdir() do dir
            f = joinpath(dir, "r.json")
            @test save_record(f, plan) == f && Base.read(f, String) == txt
            @test_throws ArgumentError save_record(f, plan)
            @test_throws ArgumentError save_record(joinpath(dir, "bad.json"), plan; times = [0.0])
            @test !ispath(joinpath(dir, "bad.json"))
        end
        @test_throws ArgumentError read(plan; times = Float64[])
        @test_throws ArgumentError read(plan; mul_times = [NaN])
        @test_throws ArgumentError read(plan; error = Inf)
        @test_throws ArgumentError read(plan; scaling = :rows)
    end
    @testset "suggest_scaling" begin
        rng = Xoshiro(20261223)
        n = 128
        logu(k) = 10 .^ (k .* (2 .* rand(rng, n) .- 1))
        X, Y, d = randn(rng, n, n), randn(rng, n, n), logu(3)
        @test suggest_scaling(X, Y).scaling === :none
        @test suggest_scaling(rand(rng, n, n), rand(rng, n, n)).scaling === :none
        # Rows of A and columns of B; the inner dimension; both. The estimate for the
        # suggested setting is back to that of evenly sized entries (2 to 10), and the
        # worst error falls with it (measured: from 2e5 or more to below 200 eps).
        for (A, B, sc) in ((logu(3) .* X, Y .* logu(3)', :outside), (X .* d', Y ./ d, :inside),
                           (logu(3) .* X .* d', Y ./ d, :both))
            s = suggest_scaling(A, B)
            @test s.scaling === sc
            @test s.estimates[sc] < 30
            @test s.estimates.none > 1000
            C, W = Float64.(big.(A) * big.(B)), abs.(A) * abs.(B)
            cw(P) = maximum(abs.(P .- C) ./ W) / eps()
            @test cw(fastmul(A, B; cutoff = 16, scaling = sc)) < cw(fastmul(A, B; cutoff = 16)) / 100
            # A common factor changes nothing, not even one that would overflow |A||B|.
            @test suggest_scaling(ldexp.(A, 900), ldexp.(B, 900)).scaling === sc
            @test suggest_scaling(Float32.(A), Float32.(B)).scaling === sc
            @test suggest_scaling(complex.(A, A), complex.(B, B)).scaling === sc
        end
        # Damage that no scaling repairs: decaying columns.
        x = rand(rng, n)
        V = [x[i]^(j - 1) for i in 1:n, j in 1:n]
        s = suggest_scaling(V, Y)
        @test s.scaling === :none && s.estimates.none > 100
        # Row maxima differ by 128, but the small entries of the product are safe.
        s = suggest_scaling([1 / (i + j - 1) for i in 1:n, j in 1:n], Y)
        @test s.scaling === :none && s.spreads.rows == 128
        @test suggest_scaling([4.0 0; 0 1], [1.0 0; 0 8]).spreads == (rows = 4.0, columns = 8.0, inner = 32.0)
        # Zero rows, zero matrices, empty matrices, rectangular and wrapped ones, wider types.
        @test suggest_scaling([X; zeros(2, n)], Y).scaling === :none
        for (A, B) in ((zeros(3, 4), ones(4, 2)), (zeros(3, 0), zeros(0, 2)), (zeros(0, 3), ones(3, 2)))
            s = suggest_scaling(A, B)
            @test s.scaling === :none && all(iszero, s.estimates) && s.spreads.rows == 1
        end
        @test suggest_scaling(X[1:50, :]', X[1:50, 1:20]).scaling === :none
        @test suggest_scaling(Diagonal(ones(4)), ones(4, 4)).scaling === :none
        @test suggest_scaling(big.(X[1:8, 1:8]), Y[1:8, 1:8]).estimates.none isa BigFloat
        @test_throws DimensionMismatch suggest_scaling(ones(2, 3), ones(2, 3))
        @test_throws ArgumentError suggest_scaling([1 2; 3 4], [1 0; 0 1])
        @test_throws ArgumentError suggest_scaling([NaN 1; 1 1], ones(2, 2))
        @inferred suggest_scaling(X, Y)
    end
    @testset "auto" begin
        # Fixed machine model: selection is deterministic.
        flat = CostModel([64], [1e10], 1e-9)
        c64 = fastmul_candidates(Float64, 64, 64, 64; model = flat)
        @test first(c64).levels == 0                     # small: mul!
        c4k = fastmul_candidates(Float64, 4096, 4096, 4096; model = flat)
        @test first(c4k).levels > 0                      # large: a fast scheme
        @test issorted([c.time for c in c4k])
        @test all(c -> c.error > 0 && c.workspace >= 0, c4k)
        # mul!: 2·4096³ flops at 1e10 flop/s.
        @test only(filter(c -> c.levels == 0, c4k)).time ≈ 2 * 4096^3 / 1e10
        # Constraints: maxerror below every fast plan, or no workspace, leave mul!.
        A = randn(Xoshiro(7), 1024, 768); B = randn(Xoshiro(8), 768, 512)
        @test isempty(plan_fastmul(:auto, A, B; model = flat, maxerror = 0.1).programs)
        @test isempty(plan_fastmul(:auto, A, B; model = flat, memory = 0).programs)
        # A predicted gain under 3% is within the model's error: mul! is taken.
        let mk(t, l; ok = true) = (levels = l, time = t, feasible = ok), pick = BilinearSchemes._autochoice
            @test pick([mk(0.98, 1), mk(1.0, 0)]).levels == 0
            @test pick([mk(0.96, 1), mk(1.0, 0)]).levels == 1
            @test pick([mk(0.5, 2; ok = false), mk(0.96, 1), mk(1.0, 0)]).levels == 1
            @test pick([mk(0.5, 2; ok = false), mk(1.0, 0), mk(1.1, 1)]).levels == 0
        end
        # mul! is the fallback: feasible even when its own predicted error is above maxerror.
        fb = only(filter(c -> c.levels == 0, fastmul_candidates(A, B; model = flat, maxerror = 0.1)))
        @test fb.feasible && fb.error > 0.1
        @test_throws DimensionMismatch fastmul_candidates(ones(3, 3), ones(2, 3); model = flat)
        # maxerror is respected: the chosen candidate is the fastest feasible one.
        cs = fastmul_candidates(A, B; model = flat, maxerror = 2, inputs = :normal)
        best = cs[findfirst(c -> c.feasible, cs)]
        @test best.error <= 2 && all(c -> c.time >= best.time, filter(c -> c.feasible, cs))
        p = plan_fastmul(:auto, A, B; model = flat, maxerror = 2, inputs = :normal)
        @test length(p.programs) == best.levels
        # The workspace estimate is the plan's workspace.
        @test workspace_length(p) == best.workspace
        # Results: same as A B to rounding (normwise, eps-relative bound with room).
        C = fastmul(A, B; scheme = :auto, model = flat)
        @test norm(C - A * B) <= 100 * eps() * norm(A) * norm(B)
        # Measured model (this machine): plans and multiplies; kept on disk between sessions.
        mktempdir() do dir
            withenv("FMM_MODEL_CACHE" => dir) do
                models = BilinearSchemes._MODELS
                empty!(models)
                @test fastmul(A, B; scheme = :auto) ≈ A * B
                m = cost_model(Float64)
                # Several BLAS threads: larger sizes too, unless this machine is too slow.
                @test all(<=(1024), m.sizes) || BLAS.get_num_threads() > 1
                @test cost_model(Float64) === m                 # cached in the session
                path = BilinearSchemes._model_path(Float64)
                @test readdir(dir) == [basename(path)]          # no temporary file left
                same(x, y) = all(getfield(x, f) == getfield(y, f) for f in fieldnames(CostModel))
                empty!(models)                                  # as in a new session
                @test cost_model(Float64) !== m && same(cost_model(Float64), m)
                # refresh replaces a stored model; an unreadable file is measured again.
                BilinearSchemes._store_model(path, flat)
                empty!(models)
                @test same(cost_model(Float64), flat)
                @test !same(cost_model(Float64; refresh = true), flat)
                write(path, "{ broken")
                empty!(models)
                @test cost_model(Float64).addtime > 0
                @test BilinearSchemes._load_model(path) !== nothing
                # Only BLAS types are stored.
                cost_model(BigFloat)
                @test length(readdir(dir)) == 1
                empty!(models)
            end
        end
        # Integer types: schemes with rational coefficients are left out.
        Ai = rand(Xoshiro(9), -5:5, 256, 256)
        ci = fastmul_candidates(Int, 256, 256, 256; model = flat)
        @test !any(c -> occursin("48", c.method), ci)
        @test fastmul(Ai, Ai; scheme = :auto, model = flat) == Ai * Ai
        @test_throws ArgumentError fastmul_candidates(Float64, 8, 8, 8; model = flat, inputs = :odd)
        @test_throws ArgumentError plan_fastmul(:fast, A, B)
        @test_throws ArgumentError CostModel([64, 32], [1.0, 1.0], 0.0)
    end
    include("skill.jl")
    include("fastpaths.jl")
end
