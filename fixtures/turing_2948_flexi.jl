# The PR body's FlexiChains and ArviZ examples, plus resuming a VNChain.
using Turing, Random
using FlexiChains: FlexiChains, VNChain

function report(tag, f)
    try
        println(tag, " => ", f())
    catch e
        println(tag, " => ERROR ", first(replace(sprint(showerror, e), '\n' => ' '), 400))
    end
end

@model demo() = x ~ Normal()
report("vnchain/1", () -> begin
    c = sample(Xoshiro(1), demo(), NUTS(), 100; chain_type=VNChain, progress=false)
    (typeof(c) <: VNChain, size(c), FlexiChains.iter_indices(c))
end)
report("vnchain/2", () -> begin
    c = sample(Xoshiro(1), demo(), NUTS(), MCMCThreads(), 100, 2; chain_type=VNChain, progress=false)
    (size(c), FlexiChains.sampling_time(c))
end)
report("vnchain/resume", () -> begin
    c = sample(Xoshiro(1), demo(), NUTS(), 10; chain_type=VNChain, save_state=true, progress=false)
    loadstate(c)
end)
report("vnchain/summary", () -> typeof(FlexiChains.summarystats(sample(Xoshiro(1), demo(), NUTS(), 50; chain_type=VNChain, progress=false))))
println("DONE")
