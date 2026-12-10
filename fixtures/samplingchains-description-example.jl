using MCMCChains
using AbstractMCMC: SamplingOutput

draws = reshape([(x = [i],) for i in 1:3], :, 1)
chain = SamplingChains(SamplingOutput(draws; iterations=3:2:7))
selected = chain[[1, 3], 1]
selected[2, 1].x  # [3]
range(selected)  # [3, 7]
