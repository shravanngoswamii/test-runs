# The PR body's FlexiChains example on the FlexiChains version this job installs.
using Turing, Random, AbstractPPL
using FlexiChains: FlexiChains, FlexiChain, VNChain

function report(tag, f)
    try
        println(tag, " => ", f())
    catch e
        println(tag, " => ERROR ", first(replace(sprint(showerror, e), '\n' => ' '), 300))
    end
end

@model demo() = x ~ Normal()
for (tag, ct) in (("VNChain", VNChain), ("FlexiChain{AbstractPPL.VarName}", FlexiChain{AbstractPPL.VarName}))
    report("$tag/1", () -> begin
        c = sample(Xoshiro(1), demo(), NUTS(), 100; chain_type=ct, progress=false)
        (typeof(c), size(c), FlexiChains.iter_indices(c))
    end)
    report("$tag/2", () -> begin
        c = sample(Xoshiro(1), demo(), NUTS(), MCMCThreads(), 100, 2; chain_type=ct, progress=false)
        (size(c), FlexiChains.sampling_time(c))
    end)
    report("$tag/state", () -> begin
        c = sample(Xoshiro(1), demo(), NUTS(), 10; chain_type=ct, save_state=true, progress=false)
        typeof(FlexiChains.last_sampler_state(c))
    end)
end
println("DONE")
