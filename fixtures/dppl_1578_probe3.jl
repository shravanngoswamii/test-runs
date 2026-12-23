# Does SMC's ess_per_step depend on the global RNG?
using Turing, DynamicPPL, Random
using AbstractMCMC: SamplingOutput
@model function demo(y)
    x ~ Normal()
    y ~ Normal(x, 1)
end
for seed in (1, 2)
    Random.seed!(seed)
    out = sample(Xoshiro(1), demo(0.5), SMC(), 50; chain_type=SamplingOutput, progress=false)
    s = out.samples[1, 1].stats
    println("seed $seed => ess=", s.ess_per_step, " logZ=", s.log_normalizing_constant, " x1=", out.samples[1, 1].params)
end
println("DONE")
