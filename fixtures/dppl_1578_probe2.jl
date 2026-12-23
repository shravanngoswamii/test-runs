# Follow-up: SMC ess_per_step and Chains hashes with missing entries.
using Turing, DynamicPPL, MCMCChains, InferenceObjects, Random, SliceSampling
using AbstractMCMC: AbstractMCMC, SamplingOutput

function report(tag, f)
    try
        println(tag, " => ", f())
    catch e
        println(tag, " => ERROR ", first(replace(sprint(showerror, e), '\n' => ' '), 300))
    end
end
h(x) = hash(map(v -> ismissing(v) ? -1.0 : isnan(v) ? 0.0 : Float64(v), vec(x)))
so(args...; kw...) = sample(args...; chain_type=SamplingOutput, progress=false, kw...)
@model function demo(y)
    x ~ Normal()
    y ~ Normal(x, 1)
end
for run in 1:2
    out = so(Xoshiro(1), demo(0.5), SMC(), 5)
    report("SMC/raw ess $run", () -> [d.stats.ess_per_step for d in out.samples[:, 1]][1:2])
    report("SMC/raw type $run", () -> typeof(out.samples[1, 1].stats))
    report("SMC/logZ $run", () -> out.samples[1, 1].stats.log_normalizing_constant)
    report("SMC/Chains col $run", () -> Chains(out)[:, Symbol("ess_per_step[1]"), 1] |> collect)
    report("SMC/idata ess $run", () -> convert(InferenceData, out).sample_stats[:ess_per_step][1:2, 1, :])
end
for (name, f) in [
    ("NUTS keepadapt", () -> so(Xoshiro(1), demo(0.5), NUTS(), 50; discard_adapt=false, verbose=false)),
    ("HMC", () -> so(Xoshiro(42), demo(0.5), HMC(0.5, 10), 5)),
    ("Emcee", () -> so(Xoshiro(1), demo(0.5), Emcee(4), 30)),
    ("Slice", () -> so(Xoshiro(42), demo(0.5), externalsampler(RandPermGibbs(SliceSteppingOut(2.0))), 5)),
]
    out = f()
    report("$name/Chains", () -> (c = Chains(out); (eltype(c.value), Tuple(names(c)), h(c.value.data))))
    report("$name/convert Chains", () -> (c = convert(Chains, out); (eltype(c.value), h(c.value.data), typeof(range(c)))))
end
println("DONE")
