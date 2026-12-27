# Tests of the AbstractAlgebra extension, with rings from AbstractAlgebra and Nemo.
# Run in a separate process from runtests.jl, like gpuarrays.jl, so that loading these
# packages cannot change the allocation tests of the main suite.
using Test
using BilinearSchemes
using BilinearSchemes: CombineOp, MultiplyOp, AccumulateOp, _ringprogram
import AbstractAlgebra
using Nemo
using Aqua
const HAS_JET = Base.find_package("JET") !== nothing    # absent on Julia nightly in CI
HAS_JET && using JET

const FMM = BilinearSchemes
FMM_slot(R) = (M = AbstractAlgebra.matrix(R, [R(rand(-5:5)) for _ in 1:2, _ in 1:2]); view(M, 1:2, 1:2))

coefs(p) = reduce(vcat, (o isa CombineOp ? o.coefs : o isa MultiplyOp ? [o.alpha] : [o.coef]
                         for o in p.ops))
structure(o::CombineOp) = (:combine, o.side, o.slot, o.srcs)
structure(o::MultiplyOp) = (:multiply, o.a, o.b, o.dest, o.overwrite)
structure(o::AccumulateOp) = (:accumulate, o.src, o.dest, o.overwrite)

@testset "AbstractAlgebra extension" begin
    EXT = Base.get_extension(FMM, :BilinearSchemesAbstractAlgebraExt)
    @test EXT !== nothing

    @testset "code quality with the extension loaded" begin
        # The main suite never loads the extension, so its Aqua and JET runs do not see it.
        @test isempty(Test.detect_ambiguities(EXT, FMM; recursive = true))
        # The extension adds methods to the package's own functions for AbstractAlgebra
        # types; anything else (a method of an AbstractAlgebra or Base function on
        # AbstractAlgebra types) would be piracy.
        Aqua.test_piracies(EXT; treat_as_own = [FMM.plan_fastmul, FMM.fastmul, FMM.fastmul!,
                                                FMM._ringprogram, FMM._combine!,
                                                FMM._accumulate!, FMM._leafmul!])
    end

    Qx, x = QQ["x"]
    K, a = number_field(x^3 - 2, "a")
    Zy, y = polynomial_ring(ZZ, "y")
    rings_all = Any[ZZ, QQ, Native.GF(7), Native.GF(2), GF(next_prime(ZZ(2)^70)), K, Zy,
                    AbstractAlgebra.GF(7), AbstractAlgebra.QQ, AbstractAlgebra.ZZ,
                    AbstractAlgebra.residue_ring(AbstractAlgebra.ZZ, 6)[1]]
    # Rings where 2 (the only denominator of the built-in schemes besides 4) is a unit.
    halves = Any[QQ, Native.GF(7), GF(next_prime(ZZ(2)^70)), K, AbstractAlgebra.GF(7),
                 AbstractAlgebra.QQ]
    noHalves = Any[ZZ, Native.GF(2), Zy, AbstractAlgebra.ZZ,
                   AbstractAlgebra.residue_ring(AbstractAlgebra.ZZ, 6)[1]]

    @testset "integer schemes map into every ring: $R" for R in rings_all,
            s in (strassen(), strassen_winograd(), classical_scheme(2, 2, 2))
        ref = SchemeProgram{Rational{BigInt}}(s)
        p = _ringprogram(s, R)
        @test p isa SchemeProgram{elem_type(R)}
        @test (p.name, p.format, p.nslots) == (ref.name, ref.format, ref.nslots)
        @test structure.(p.ops) == structure.(ref.ops)
        @test all(c -> AbstractAlgebra.parent(c) == R, coefs(p))
        @test coefs(p) == [R(Integer(c)) for c in coefs(ref)]
        @test _ringprogram(s, R; cse = false).ops |> length ==
              length(SchemeProgram{Rational{BigInt}}(s; cse = false).ops)
    end

    @testset "rational coefficients where the denominator is a unit: $R" for R in halves
        s = dps48(:accurate_261)
        ref = SchemeProgram{Rational{BigInt}}(s)
        p = _ringprogram(s, R)
        @test structure.(p.ops) == structure.(ref.ops)
        # c = n/d in R means d c = n, which also holds after reduction modulo p.
        @test all(R(denominator(c)) * cR == R(numerator(c)) for (c, cR) in zip(coefs(ref), coefs(p)))
        @test any(c -> !isinteger(c), coefs(ref))    # the test does exercise a fraction
    end
    @test _ringprogram(dps48(:accurate_261), Native.GF(7)) |> coefs |> Set ⊆
          Set(Native.GF(7).(0:6))

    @testset "rational coefficients refused where 2 is not a unit: $R" for R in noHalves
        err = try
            _ringprogram(dps48(:accurate_261), R); nothing
        catch e
            e
        end
        @test err isa ArgumentError
        @test occursin("not a unit", sprint(showerror, err))
    end

    @testset "programs as input" begin
        R = Native.GF(7)
        @test structure.(_ringprogram(SchemeProgram(strassen(), Int), R).ops) ==
              structure.(SchemeProgram(strassen(), Int).ops)
        @test coefs(_ringprogram(SchemeProgram(dps48(:accurate_261), Rational{Int}), R)) ==
              coefs(_ringprogram(dps48(:accurate_261), R))
        # A program already over R is kept; one over another ring with the same element
        # type, or with floating-point coefficients, is refused.
        p7 = _ringprogram(strassen_winograd(), R)
        @test coefs(_ringprogram(p7, R)) == coefs(p7)
        @test_throws ArgumentError _ringprogram(p7, Native.GF(11))
        @test_throws ArgumentError _ringprogram(SchemeProgram(strassen(), Float64), R)
    end

    # Random entries that exercise each ring (small, so classical products stay cheap).
    rnd(R) = R == K ? K(rand(-3:3)) + rand(-3:3) * a + rand(-3:3) * a^2 :
             R == Zy ? Zy(rand(-3:3, rand(1:3))) : R(rand(-9:9))
    mat(R, m, n) = AbstractAlgebra.matrix(R, [rnd(R) for _ in 1:m, _ in 1:n])

    @testset "fastmul equals A * B: $R" for R in rings_all
        schemes = Any[strassen(), strassen_winograd(), classical_scheme(2, 2, 2),
                      [strassen(), strassen_winograd()],
                      read_perminov_reduced(joinpath(@__DIR__, "data", "perminov",
                                                     "2x2x2_m7_cr15_cn24_ZT_reduced.json"))]
        R in halves && append!(schemes, [dps48(:accurate_261), dps48(), dps48(:accurate_261; program = :plinopt),
                                         [dps48(:accurate_261), strassen_winograd()]])
        for s in schemes, (M, K_, N) in ((8, 8, 8), (9, 10, 11), (7, 5, 3), (1, 6, 2)),
                cse in (true, false)
            A, B = mat(R, M, K_), mat(R, K_, N)
            A0, B0 = deepcopy(A), deepcopy(B)
            @test fastmul(A, B; scheme = s, cutoff = 1, cse) == A0 * B0
            @test A == A0 && B == B0    # inputs untouched (elements may be mutable)
        end
        # α and β, as ring elements and as integers; β = 0 must not read C.
        A, B, C0 = mat(R, 9, 10), mat(R, 10, 11), mat(R, 9, 11)
        plan = plan_fastmul(strassen_winograd(), A, B; cutoff = 2)
        @test length(plan.programs) == 2
        rec = sprint(save_record, plan)
        @test occursin(scheme_hash(strassen_winograd()), rec) && occursin("\"rank\": 7", rec)
        toR(x) = x isa Bool ? R(Int(x)) : R(x)
        for (α, β) in ((true, false), (1, 1), (R(3), R(2)), (-1, R(5)), (R(2), 0))
            C = deepcopy(C0)
            @test fastmul!(C, A, B, plan, α, β) == A * B * toR(α) + C0 * toR(β)
        end
        # α = 0 computes no product: A and B are not used, whatever β is.
        for β in (0, 1, R(2), -1)
            C = deepcopy(C0)
            @test fastmul!(C, A, B, plan, 0, β) === C
            @test C == C0 * toR(β)
        end
        # A plan is reused for every product of its size and ring.
        A2, B2 = mat(R, 9, 10), mat(R, 10, 11)
        @test fastmul(A2, B2, plan) == A2 * B2
        @test fastmul(A, B, plan) == A * B
    end

    @testset "C sharing element objects with A: $R" for R in (K, Zy, AbstractAlgebra.QQ, QQ)
        # Generic matrices hold Julia objects as elements, and some (number-field
        # elements) are updated in place; C's old elements must not be written through.
        A, B = mat(R, 9, 9), mat(R, 9, 9)
        A0 = deepcopy(A)
        s = R == Zy ? strassen_winograd() : dps48(:accurate_261)    # 1/2 is not in ℤ[y]
        plan = plan_fastmul(s, A, B; cutoff = 1)
        for (α, β) in ((1, 0), (R(3), 1), (-1, R(2)))
            C = deepcopy(A)
            if C isa AbstractAlgebra.Generic.Mat
                C.entries .= A.entries          # same objects as A
            end
            @test fastmul!(C, A, B, plan, α, β) == A0 * B * R(α) + A0 * R(β)
            @test A == A0
            # With α = 0 too, also when C is written to again afterwards.
            if C isa AbstractAlgebra.Generic.Mat
                C.entries .= A.entries
            else
                C = deepcopy(A)
            end
            @test fastmul!(C, A, B, plan, 0, β) == A0 * R(β)
            fastmul!(C, A, B, plan, 1, 1)
            @test A == A0
        end
    end

    @testset "below the cut-off and empty sizes" begin
        R = QQ
        A, B = mat(R, 5, 4), mat(R, 4, 3)
        @test isempty(plan_fastmul(strassen(), A, B).programs)    # default cut-off
        @test fastmul(A, B) == A * B
        @test fastmul(mat(R, 0, 3), mat(R, 3, 2)) == zero_matrix(R, 0, 2)
        @test fastmul(mat(R, 3, 0), mat(R, 0, 2); cutoff = 1) == zero_matrix(R, 3, 2)
    end

    @testset "errors" begin
        F7, F11 = Native.GF(7), Native.GF(11)
        A, B = mat(F7, 4, 4), mat(F7, 4, 4)
        plan7 = plan_fastmul(strassen(), A, B; cutoff = 1)
        @test_throws ArgumentError fastmul(A, mat(F11, 4, 4))
        @test_throws ArgumentError fastmul(mat(F11, 4, 4), mat(F11, 4, 4), plan7)
        @test_throws DimensionMismatch fastmul(A, mat(F7, 3, 4))
        @test_throws DimensionMismatch fastmul(mat(F7, 4, 6), mat(F7, 6, 4), plan7)
        @test_throws ArgumentError fastmul!(A, A, B, plan7)
        @test_throws ArgumentError fastmul(mat(ZZ, 8, 8), mat(ZZ, 8, 8); scheme = dps48(),
                                           cutoff = 1)
        @test_throws ArgumentError plan_fastmul(strassen(), A, B; cutoff = 0)
        # :auto has no models for rings: a clear error, also with its own keywords.
        for f in (() -> plan_fastmul(:auto, A, B), () -> plan_fastmul(:auto, A, B; maxerror = 1),
                  () -> fastmul(A, B; scheme = :auto), () -> fastmul(A, B; scheme = :auto, maxdepth = 0),
                  () -> fastmul!(deepcopy(A), A, B; scheme = :auto), () -> plan_fastmul(:fast, A, B))
            @test_throws ArgumentError f()
        end
    end

    @testset "static analysis (JET) of the extension's entry points" begin
        if HAS_JET
            for R in (ZZ, Native.GF(7), K, AbstractAlgebra.QQ)
                # Function form, not the @test_call macro: a macro is expanded when the
                # file is parsed, which fails where JET is absent (nightly in CI).
                A, B = mat(R, 6, 6), mat(R, 6, 6)
                plan = plan_fastmul(strassen_winograd(), A, B; cutoff = 1)
                JET.test_call((X, Y) -> fastmul(X, Y; cutoff = 1), (typeof(A), typeof(B));
                              target_modules = (FMM, EXT))
                JET.test_call(fastmul!, (typeof(A), typeof(A), typeof(B), typeof(plan), Int, Int);
                              target_modules = (FMM, EXT))
            end
        else
            @test_skip "JET not installed"
        end
    end

    @testset "a combination that reads its own slot" begin
        # Not produced by the built-in schemes; the extension copes with it anyway.
        R = K
        X = mat(R, 4, 4)
        slots = [FMM_slot(R) for _ in 1:2]
        old = deepcopy(slots[1])
        FMM._combine!(slots[1], X, 2, 2, 2, slots, [-1, 3], [R(2), R(1)])
        @test slots[1] == old * R(2) + view(X, 1:2, 3:4)
    end
    @testset "⟨1,1,1⟩ scheme refused by the planner" begin
        A = AbstractAlgebra.matrix(AbstractAlgebra.GF(7), [AbstractAlgebra.GF(7)(i + j) for i in 1:16, j in 1:16])
        @test_throws ArgumentError plan_fastmul(classical_scheme(1, 1, 1), A, A; cutoff = 2)
    end
end
