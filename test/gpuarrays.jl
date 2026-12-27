# GPU-style arrays: run by runtests.jl in a separate Julia process (see the note there).
using BilinearSchemes
using JLArrays
using LinearAlgebra
using Random
using Test

@testset "fastmul on GPU-style arrays (JLArrays)" begin
    # JLArray is GPUArrays' reference array type: GPU semantics on the CPU, no scalar
    # indexing. A plan for it keeps its workspace as JLArrays, combines blocks with
    # broadcasts and uses the array type's own mul! at the leaves, so this exercises the
    # path Metal.jl and CUDA.jl arrays take.
    rng = Xoshiro(20261210)
    γ = growth_factor(strassen_winograd())
    reduced = read_perminov_reduced(joinpath(@__DIR__, "data", "perminov", "3x3x3_m23_cr55_cn122_ZT_reduced.json"))
    for s in (strassen_winograd(), dps48(:accurate), [dps48(:rational), strassen()], reduced),
            cse in (false, true), (M, K, N) in ((64, 64, 64), (37, 41, 35))
        A, B = randn(rng, M, K), randn(rng, K, N)
        Ad, Bd = JLArray(A), JLArray(B)
        plan = plan_fastmul(s, Ad, Bd; cutoff = 4, cse)
        @test !isempty(plan.programs)
        @test occursin("\"array\": \"JLArray\"", sprint(save_record, plan))
        @test all(x -> parent(x) isa JLArray, (v for lvl in plan.slots for side in lvl for v in side))
        Cd = fastmul(Ad, Bd, plan)
        @test Cd isa JLArray
        # Same bound as the CPU tests: O(γ^ℓ ε), with γ ≤ 40 for these schemes.
        ℓ = length(plan.programs)
        @test norm(Array(Cd) - A * B) / (norm(A) * norm(B)) <= 4 * 40.0^ℓ * eps()
    end
    # α and β, and the convenience method, which plans for the output's array type.
    A, B, C0 = randn(rng, 32, 32), randn(rng, 32, 32), randn(rng, 32, 32)
    Cd = JLArray(C0)
    fastmul!(Cd, JLArray(A), JLArray(B), 2.0, -1.0; cutoff = 4)
    @test Array(Cd) ≈ 2 * A * B - C0
end
