using MCMCChains, AbstractMCMC, Random, Statistics, Test
using AbstractMCMC: ParamsWithStats, SamplingOutput

println("Julia ", VERSION, ", MCMCChains ", pkgversion(MCMCChains), ", AbstractMCMC ", pkgversion(AbstractMCMC))

macro t(label, ex)
    quote
        r = try
            string("ok  ", repr($(esc(ex)); context = :limit => true))
        catch e
            string("ERR ", first(sprint(showerror, e), 110))
        end
        println(rpad($(esc(label)), 40), first(replace(r, "\n" => " "), 150))
    end
end

struct M <: AbstractMCMC.AbstractModel end
struct S <: AbstractMCMC.AbstractSampler end
function AbstractMCMC.step(rng::Random.AbstractRNG, ::M, ::S, state = nothing; kwargs...)
    x = randn(rng, 3)
    names = [Symbol("x[1]"), Symbol("x[2]"), :y]
    return ParamsWithStats((values = x, names = names), (lp = -sum(abs2, x),)), nothing
end

const HEAD = isdefined(MCMCChains, :Chains2)
const Tag = HEAD ? MCMCChains.MCMCChainsTag : Nothing
const CT = HEAD ? MCMCChains.Chains2 : SamplingOutput

# The PR body example.
draws = [ParamsWithStats((values = [randn()], names = [:x]), (;)) for _ = 1:100, _ = 1:2]
output = SamplingOutput(draws; tag = Tag)
@t "body: output isa Chains2" HEAD && output isa Chains2
@t "body: summarystats(output)" isequal(summarystats(output).nt, summarystats(Chains(output)).nt)

@t "sample one chain" typeof(sample(Xoshiro(1), M(), S(), 50; chain_type = CT, progress = false)) <: CT
@t "MCMCSerial" sample(Xoshiro(1), M(), S(), MCMCSerial(), 50, 3; chain_type = CT, progress = false) isa CT
@t "MCMCThreads" sample(Xoshiro(1), M(), S(), MCMCThreads(), 50, 3; chain_type = CT, progress = false) isa CT
@t "discard_initial and thinning" sample(Xoshiro(1), M(), S(), 50; chain_type = CT, progress = false, discard_initial = 10, thinning = 2) isa CT

out = sample(Xoshiro(1), M(), S(), MCMCSerial(), 200, 3; chain_type = CT, progress = false)
chn = Chains(out)
for f in (summarystats, mean, hpd, ess, rhat, mcse, quantile)
    @t string(f) isequal(f(out).nt, f(chn).nt)
end
@t "summarystats sections" summarystats(out; sections = :internals).nt.parameters
@t "summarystats append_chains=false" length(summarystats(out; append_chains = false))
@t "quantile q" isequal(quantile(out; q = [0.1, 0.9]).nt, quantile(chn; q = [0.1, 0.9]).nt)
@t "ess kind=:tail" isequal(ess(out; kind = :tail).nt, ess(chn; kind = :tail).nt)
@t "names(out)" names(out) == names(chn)
@t "names(out, :internals)" names(out, :internals)
@t "describe(io, out)" occursin("Summary Statistics", sprint(describe, out))
@t "describe(out)" (redirect_stdout(() -> describe(out), devnull); true)
@t "mean(chn, :y)" mean(chn, :y)
@t "mean(out, :y)" mean(out, :y)
@t "mean(out, [:y])" mean(out, [:y])
@t "ess_rhat(out)" ess_rhat(out).nt.parameters
@t "out[11:60, :] summarystats" summarystats(out[11:60, :]).nt.parameters
@t "chainscat summarystats" size(Chains(AbstractMCMC.chainscat(out, out)))
@t "untagged summarystats" summarystats(SamplingOutput(out.samples))
@t "show(Chains2)" HEAD && sprint(show, Chains2)

# The MCMCChainsTag docstring example.
d4 = [ParamsWithStats((values = [float(i)], names = [:x]), (;)) for i = 1:4, _ = 1:2]
@t "docstring: mean(output)[:x, :mean]" mean(SamplingOutput(d4; tag = Tag))[:x, :mean]

amb(mods...) = filter(
    a -> any(m -> endswith(string(m.file), "sampling_output.jl"), a),
    Test.detect_ambiguities(mods...; recursive = true),
)
@t "ambiguities from sampling_output.jl" length(amb(MCMCChains, AbstractMCMC, Statistics, Base))

using StatsPlots
ENV["GKSwstype"] = "nul"
@t "plot(out)" typeof(plot(out))
@t "plot(out, :y)" typeof(plot(out, :y))
@t "plot(out; seriestype=:traceplot)" typeof(plot(out; seriestype = :traceplot))
@t "density(out)" typeof(density(out))
@t "traceplot(out)" typeof(traceplot(out))
