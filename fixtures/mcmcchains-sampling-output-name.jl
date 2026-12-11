using MCMCChains, Test
using AbstractMCMC: SamplingOutput

@testset "SamplingOutputChains public name" begin
    if only(ARGS) == "before"
        @test_throws UndefVarError SamplingOutputChains
    else
        draws = reshape([(x = [i],) for i in 1:3], :, 1)
        chain = SamplingOutputChains(SamplingOutput(draws; iterations=3:2:7))
        selected = chain[[1, 3], 1]
        @test selected[2, 1].x == [3]
        @test range(selected) == [3, 7]
        @test !isdefined(MCMCChains, :SamplingChains)
    end
end
