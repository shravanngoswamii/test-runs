using Turing, Test, StableRNGs
using AbstractMCMC: SamplingOutput
import DynamicPPL, MCMCChains

Turing.setprogress!(false)
@model demo() = x ~ Normal()

@testset "SamplingOutput and return types" begin
    output = sample(StableRNG(7), demo(), Emcee(4), 5; chain_type=SamplingOutput)
    @test size(output) == (only(ARGS) == "base" ? (5, 1) : (5, 4))

    draws = sample(StableRNG(7), demo(), NUTS(), 5; chain_type=SamplingOutput)
    @test size(draws) == (5, 1)
    @test draws[1, 1] isa DynamicPPL.ParamsWithStats
    @test sample(StableRNG(7), demo(), MH(), 5) isa Turing.VNChain
    @test sample(StableRNG(7), demo(), MH(), 5; chain_type=MCMCChains.Chains) isa
        MCMCChains.Chains
end
