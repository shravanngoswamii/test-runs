using AbstractMCMC: SamplingOutput, chainscat, chainsstack
using MCMCChains: SamplingChains
using Test

draws = [(x = [i, j],) for i in 1:4, j in 1:2]
output = SamplingOutput(draws; iterations=[2, 4, 7, 11], sampler_states=[[1], [2]])
chain = SamplingChains(output)
parts = [chain[:, 2], chain[:, 1]]

@testset "Combine SamplingChains" begin
    for combine in (parts -> chainscat(parts...), chainsstack)
        result = combine(parts)
        if only(ARGS) == "base"
            @test result isa Array{<:SamplingChains,3}
        else
            @test result isa SamplingChains
            @test result.output.samples == draws[:, [2, 1]]
            @test range(result) == [2, 4, 7, 11]
            @test isequal(result.output.sampling_stats, output.sampling_stats[[2, 1]])
            @test result.output.sampler_states == [[2], [1]]
            @test_throws ArgumentError combine([chain[1:2, 1], chain[2:3, 2]])
        end
    end
end
