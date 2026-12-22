using DynamicPPL, Distributions, MCMCChains
using AbstractMCMC: AbstractMCMC

@model function f()
    k ~ Categorical([0.5, 0.5])
    m ~ Normal()
end

draws = [ParamsWithStats(InitFromPrior(), f()) for _ in 1:1000, _ in 1:4]
output = AbstractMCMC.SamplingOutput(draws)

println(eltype(Chains(output).value))
println(eltype(convert(Chains, output).value))
display(summarystats(Chains(output)))
display(summarystats(convert(Chains, output)))
T = AbstractMCMC.ParamsWithStats{<:NamedTuple{(:values, :names)}}
display(convert(T, draws[1]).params)
