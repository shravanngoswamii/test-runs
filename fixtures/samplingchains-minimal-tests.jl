import AbstractMCMC

@testset "SamplingChains" begin
    if pkgversion(AbstractMCMC) >= v"5.18.0"
        draws = [(x = [i, j],) for i = 1:3, j = 1:2]
        chain = SamplingChains(AbstractMCMC.SamplingOutput(draws; iterations = 3:2:7))
        selected = chain[[begin, end], 2]

        @test size(selected) == (2, 1)
        @test range(selected) == [3, 7]
        @test selected[2, 1] === draws[3, 2]
        @test parent(selected.output.samples) === draws

        parts = [chain[:, 1], chain[:, 2]]
        @test AbstractMCMC.chainscat(parts...) isa SamplingChains
        @test AbstractMCMC.chainsstack(parts) isa SamplingChains
    else
        @test !isdefined(MCMCChains, :SamplingChains)
    end
end
