# Where the time of fastmul! goes, for the performance page.
#
#   julia --project=benchmark benchmark/overhead.jl [--threads=1|default]
#
# For a plan with d levels of a rank-r scheme, the leaves are r^d products of the leaf
# block size (for N a power of 2, no peeling). Their time is measured directly with mul! on
# blocks of that size; the rest of fastmul!'s time is block additions plus interpreter
# overhead. The interpreter's own cost is bounded by timing the program on 1 × 1 blocks,
# where every block operation is a few flops plus the call overhead, and multiplying by the
# number of operations the plan executes. This is an upper bound: it includes the cost of
# the BLAS calls on 1 × 1 blocks.
using BilinearSchemes
using LinearAlgebra
using Printf
using Random

const THREADS = let m = match(r"--threads=(\w+)", join(ARGS, " "))
    m === nothing ? "1" : m[1]
end
THREADS == "default" || BLAS.set_num_threads(parse(Int, THREADS))

function besttime(f; mintime = 1.0, minruns = 3, maxruns = 50)
    f()
    ts = Float64[]
    while length(ts) < minruns || (sum(ts) < mintime && length(ts) < maxruns)
        push!(ts, @elapsed f())
    end
    return minimum(ts)
end

# Operations executed by a plan: each level's program runs once per product of the level above.
function opcount(plan)
    calls, total = 1, 0
    for prog in plan.programs
        total += calls * length(prog.ops)
        calls *= rank(prog)
    end
    return total
end

println("Julia ", VERSION, ", ", Sys.CPU_NAME, ", ", BLAS.get_num_threads(), " BLAS thread(s)")
rng = Xoshiro(1)
for (name, s, N, cutoff) in (("Strassen–Winograd", strassen_winograd(), 4096, 512),
                             ("48 accurate_261", dps48(:accurate_261), 4096, 256))
    A, B, C = rand(rng, N, N), rand(rng, N, N), zeros(N, N)
    plan = plan_fastmul(s, A, B; cutoff)
    d = length(plan.programs)
    leaf = plan.levels[end] .÷ plan.programs[end].format
    t = besttime(() -> fastmul!(C, A, B, plan))
    Al, Bl, Cl = rand(rng, leaf[1], leaf[2]), rand(rng, leaf[2], leaf[3]), zeros(leaf[1], leaf[3])
    nleaves = prod(rank, plan.programs)
    tleaf = nleaves * besttime(() -> mul!(Cl, Al, Bl))
    # Interpreter cost per operation, on 1 × 1 blocks.
    prog = SchemeProgram(s, Float64)
    n, m, p = prog.format
    a, b, c = rand(n, m), rand(m, p), zeros(n, p)
    slots = Tuple([zeros(1, 1) for _ in 1:prog.nslots[i]] for i in 1:3)
    perop = besttime(() -> run_program!(c, a, b, prog, slots)) / length(prog.ops)
    tint = perop * opcount(plan)
    @printf("%s, N = %d, cutoff %d, %d level(s), leaf %s:\n", name, N, cutoff, d, leaf)
    @printf("  total %.3f s; leaf products %.3f s (%.0f%%); additions and other %.3f s (%.0f%%)\n",
            t, tleaf, 100tleaf / t, t - tleaf, 100(t - tleaf) / t)
    @printf("  interpreter: %.0f ns per operation × %d operations = %.2g s (%.3f%%)\n",
            1e9perop, opcount(plan), tint, 100tint / t)
end
