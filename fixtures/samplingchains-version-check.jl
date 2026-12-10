import AbstractMCMC
using MCMCChains
using Test

@testset "SamplingChains PR" begin
    mode = only(ARGS)
    if mode == "head"
        include("samplingchains-minimal-tests.jl")
        include("samplingchains-description-example.jl")
        @test selected[2, 1].x == [3]
        @test range(selected) == [3, 7]
    elseif mode == "old"
        @test pkgversion(AbstractMCMC) == v"5.17.0"
        include("samplingchains-minimal-tests.jl")
        output = AbstractMCMC.SamplingOutput(reshape(collect(1:4), 2, 2))
        @test output[:, :] isa Matrix
        @test size(Chains(reshape([1.0, 2.0], 2, 1, 1), [:x])) == (2, 1, 1)
    else
        err = try
            include("samplingchains-description-example.jl")
        catch caught
            caught
        end
        @test err isa LoadError && err.error isa UndefVarError
    end
end
