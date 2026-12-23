# The scripts of the Claude skill (skills/fast-matrix-multiplication/scripts): they must keep
# working when the package's API changes. Small sizes; the catalogue test downloads nothing.

@testset "Claude skill scripts" begin
    dir = joinpath(dirname(@__DIR__), "skills", "fast-matrix-multiplication", "scripts")
    threads = BLAS.get_num_threads()
    function load(file)
        # A real module, which has its own `include`: on Julia 1.15 `Module()` has one too, and
        # defining it again is an error.
        m = Core.eval(Main, Expr(:module, true, gensym(:skill), Expr(:block)))
        Base.include(m, joinpath(dir, file))
        return m
    end
    run(m, args...) = (io = IOBuffer(); r = Base.invokelatest(Base.invokelatest(getglobal, m, :main), collect(String, args); io);
                       (r, String(take!(io))))
    mktempdir() do cache
        withenv("FMM_MODEL_CACHE" => cache) do
            try
                advise = load("advise.jl")
                best, out = run(advise, "--size=512", "--blas-threads=1", "--maxerror=0.1", "--inputs=normal")
                @test best.levels == 0 && occursin("plain mul!", out) && occursin("below the predicted error", out)
                best, out = run(advise, "--size=300,200,100", "--type=Float32", "--memory-gb=0.001")
                @test occursin("PREDICTIONS", out) && occursin("<- chosen", out)
                @test_throws ErrorException run(advise, "--size=512", "--maxerr=1")     # typo
                @test_throws ErrorException run(advise, "--size=512,2")

                measure = load("measure.jl")
                r, out = run(measure, "--size=130,120,110", "--type=Float32", "--runs=1", "--inputs=nonnegative")
                @test occursin("MEASURED", out) && all(0 .< r.errors .< 50) && all(>(0), r.times)
                r, out = run(measure, "--size=4096", "--estimate")
                @test r === nothing && !occursin("MEASURED", out)
                r, out = run(measure, "--size=130", "--runs=1", "--estimate=false", "--memory-gb=0")
                @test occursin("MEASURED", out) && occursin(":auto (0 levels", out)
                @test_throws ErrorException run(measure, "--size=130", "--estimate=no")
                # The error estimate against the error computed directly.
                A, B = rand(Xoshiro(1), Float32, 200, 150), randn(Xoshiro(2), Float32, 150, 180)
                C = A * B
                direct = norm(Float64.(C) - Float64.(A) * Float64.(B)) / (norm(A) * norm(B)) / eps(Float32)
                est = Base.invokelatest(Base.invokelatest(getglobal, measure, :normwise_error), C, A, B;
                                        vectors = 20)
                @test 0.8 < est / direct < 1.25     # 20 × 200 squared normal-like terms

                report = load("scheme_report.jl")
                s, out = run(report, "--builtin=accurate_261")
                @test s.format == (4, 4, 4) && occursin("passed", out) && occursin("319 with", out)
                _, out = run(report, "--list", "--format=3,3,3")
                @test occursin("rank 23", out)
                flag(args...) = Base.invokelatest(Base.invokelatest(getglobal, report, :flag),
                                                  Dict{String,String}(args...), "list")
                @test flag("list" => "true") && !flag("list" => "false") && !flag()
                s, out = run(report, "--json=$(joinpath(@__DIR__, "data", "perminov", "2x3x7_m35_Q.json"))")
                @test rank(s) == 35 && occursin("denominator of a coefficient: 51", out)
                # A format the index has only in another order.
                i = findfirst(e -> isempty(perminov_index(format = reverse(e.format))), perminov_index())
                if i !== nothing
                    f = perminov_index()[i].format
                    s, out = run(report, "--format=$(join(reverse(f), ','))")
                    @test s === nothing && occursin("permuted format $(join(f, ','))", out)
                end
            finally
                BLAS.set_num_threads(threads)
                empty!(BilinearSchemes._MODELS)
            end
        end
    end
end
