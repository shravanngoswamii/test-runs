using AbstractMCMC
using MCMCChains
using Random

println("MCMCChains ", pkgversion(MCMCChains), " AbstractMCMC ", pkgversion(AbstractMCMC))
println("threads ", Threads.nthreads())

function message(f)
    try
        r = f()
        return "OK $(typeof(r).name.name) size=$(size(r)) names=$(names(r))"
    catch e
        return "$(nameof(typeof(e))): $(sprint(showerror, e))"
    end
end
show_case(label, f) = println(rpad(label, 34), " => ", message(f))

ys(r) = [Symbol("y[$i]") for i in r]
chn = Chains(rand(10, 2, 1), [:x, Symbol("y[1]")])
longer = Chains(rand(10, 3, 1), [:x, Symbol("y[1]"), Symbol("y[2]")])
reordered = Chains(rand(10, 2, 1), [Symbol("y[1]"), :x])
other = Chains(rand(10, 2, 1), [:x, :z])
only_x = Chains(rand(10, 1, 1), [:x])
ten_more = Chains(rand(10, 11, 1), [:x; ys(1:10)])
eleven_more = Chains(rand(10, 12, 1), [:x; ys(1:11)])
with_lp = Chains(rand(10, 3, 1), [:x, Symbol("y[1]"), :lp], (internals=[:lp],))
two_chains = Chains(rand(10, 3, 2), [:x, Symbol("y[1]"), Symbol("y[2]")])

println("\n## Messages from public calls")
show_case("chainscat(chn, longer)", () -> chainscat(chn, longer))
show_case("chainscat(longer, chn)", () -> chainscat(longer, chn))
show_case("chainsstack([chn, chn, longer])", () -> chainsstack([chn, chn, longer]))
show_case("chainscat(chn, chn, longer)", () -> chainscat(chn, chn, longer))
show_case("chainscat(chn, longer, other)", () -> chainscat(chn, longer, other))
show_case("vcat(chn, longer 11:20)", () -> vcat(chn, setrange(longer, 11:20)))
show_case("cat dims=1", () -> cat(chn, setrange(longer, 11:20); dims=1))
show_case("cat dims=3", () -> cat(chn, longer; dims=3))
show_case("chainscat(chn, reordered)", () -> chainscat(chn, reordered))
show_case("vcat(chn, reordered 11:20)", () -> vcat(chn, setrange(reordered, 11:20)))
show_case("chainscat(chn, other) both sides", () -> chainscat(chn, other))
show_case("chainscat(only_x, ten_more)", () -> chainscat(only_x, ten_more))
show_case("chainscat(only_x, eleven_more)", () -> chainscat(only_x, eleven_more))
show_case("chainscat(chn, with_lp) internals", () -> chainscat(chn, with_lp))
show_case("chainscat(chn, two_chains)", () -> chainscat(chn, two_chains))
show_case("vcat range check first", () -> vcat(chn, longer))
y3 = Chains(rand(10, 4, 1), [:x; ys(1:3)])
show_case("chainscat(chn, longer, y3)", () -> chainscat(chn, longer, y3))
show_case("chainsstack([longer, chn, y3])", () -> chainsstack([longer, chn, y3]))

println("\n## Controls that should still work")
same = Chains(reshape(collect(1.0:20.0), 10, 2, 1), [:x, Symbol("y[1]")])
same2 = Chains(reshape(collect(21.0:40.0), 10, 2, 1), [:x, Symbol("y[1]")])
c3 = chainscat(same, same2)
println("chainscat same names: size=", size(c3), " sum=", sum(c3.value.data))
c1 = vcat(same, setrange(same2, 11:20))
println("vcat same names: size=", size(c1), " range=", range(c1), " sum=", sum(c1.value.data))
c2 = hcat(same, Chains(ones(10, 1, 1), [:z]))
println("hcat new name: size=", size(c2), " names=", names(c2))
show_case("hcat duplicate name", () -> hcat(same, same2))

println("\n## AbstractMCMC sample with a draw-dependent number of parameters")
struct DimModel <: AbstractMCMC.AbstractModel end
struct DimSampler <: AbstractMCMC.AbstractSampler
    p::Float64
end
function draw(rng, s::DimSampler)
    k = rand(rng) < s.p ? 2 : 1
    return (; k, y=randn(rng, k))
end
AbstractMCMC.step(rng::AbstractRNG, ::DimModel, s::DimSampler; kwargs...) = (draw(rng, s), nothing)
AbstractMCMC.step(rng::AbstractRNG, ::DimModel, s::DimSampler, state; kwargs...) =
    (draw(rng, s), nothing)
function AbstractMCMC.bundle_samples(
    samples::Vector, ::DimModel, ::DimSampler, state, ::Type{Chains}; kwargs...
)
    K = maximum(d -> d.k, samples)
    nms = [:k; ys(1:K)]
    vals = Array{Union{Missing,Float64}}(missing, length(samples), length(nms), 1)
    for (i, d) in enumerate(samples)
        vals[i, 1, 1] = d.k
        vals[i, 2:(1 + d.k), 1] .= d.y
    end
    return Chains(vals, nms)
end

for (label, ensemble) in (("MCMCSerial", MCMCSerial()), ("MCMCThreads", MCMCThreads()))
    found = false
    for seed in 1:100
        r = message(() -> sample(Xoshiro(seed), DimModel(), DimSampler(0.2), ensemble, 3, 2; chain_type=Chains, progress=false))
        if !startswith(r, "OK")
            println(rpad("$label seed=$seed", 34), " => ", r)
            found = true
            break
        end
    end
    found || println("$label: no seed in 1:100 gave differing names")
    ctrl = sample(Xoshiro(1), DimModel(), DimSampler(0.0), ensemble, 5, 2; chain_type=Chains, progress=false)
    println(rpad("$label fixed-size control", 34), " => size=", size(ctrl), " sum=", round(sum(skipmissing(ctrl.value.data)); digits=6))
end

println("\n## @test_throws with a message pattern")
using Test
ts = Test.DefaultTestSet("pattern")
Test.push_testset(ts)
@test_throws "not in all chains: y[2]." chainscat(chn, longer)
@test_throws "different order" chainscat(chn, reordered)
Test.pop_testset()
println("results: ", [typeof(r).name.name for r in ts.results])
