using DynamicPPL, Distributions, MCMCChains

using AbstractMCMC: SamplingOutput

@model demo() = x ~ Normal()

draws = [DynamicPPL.ParamsWithStats(InitFromPrior(), demo()) for _ in 1:5, _ in 1:1];

output = SamplingOutput(draws; iterations=11:2:19);

chn = convert(Chains, output);

range(chn)

step(chn)

range(Chains(output))

chn
