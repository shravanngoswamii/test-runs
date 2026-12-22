# The candidate line for test/ext/DynamicPPLMCMCChainsExt.jl.
include("common.jl")
using AbstractMCMC: AbstractMCMC
using DynamicPPL, MCMCChains
samples = fill(ParamsWithStats(VarNamedTuple(; x=1), (; ess=[2, 3])), 1, 1)
output = AbstractMCMC.SamplingOutput(samples; iterations=big.(3:2:3), sampler_states=[:saved])
chain = convert(MCMCChains.Chains, output)
t(() -> isequal(MCMCChains.Chains(output).value, chain.value), "Chains(output).value == convert value")
t(() -> names(MCMCChains.Chains(output)) == names(chain), "names")
