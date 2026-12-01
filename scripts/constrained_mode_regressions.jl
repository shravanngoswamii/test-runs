using Turing, StatsBase, Test, Random
Random.seed!(23)
source = read("target/test/optimisation/Optimisation.jl", String)
first_block = findfirst("    @testset \"Optimization with different linked dimensionality\"", source).start
last_block = findnext("    @testset \"with :=\"", source, first_block).start
regressions = source[first_block:prevind(source, last_block)]
if get(ENV, "EXPECT_FIX", "false") == "true"
    include_string(Main, regressions)
else
    try
        @testset "New regressions on base" begin
            include_string(Main, regressions)
        end
    catch e
        @assert e isa Test.TestSetException
        @assert e.fail == 2 && e.error == 0
        println("Both new regressions expose the defect on base")
        exit(0)
    end
    error("The new regressions did not fail on base")
end
