using DynamicPPL, Distributions, MCMCChains, Random

using AbstractMCMC: SamplingOutput

@model function demo()
    k ~ Categorical([0.5, 0.5])
    m ~ Normal()
end;

Random.seed!(42);

draws = [DynamicPPL.ParamsWithStats(InitFromPrior(), demo()) for _ in 1:1000, _ in 1:4];

output = SamplingOutput(draws);

summarystats(Chains(output))

summarystats(convert(Chains, output))

eltype(Chains(output).value)

eltype(convert(Chains, output).value)
