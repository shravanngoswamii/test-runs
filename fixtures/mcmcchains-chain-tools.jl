using AbstractMCMC: SamplingOutput
using LinearAlgebra: I
using Random: Xoshiro
using Test, Turing
import MCMCChains, StatsPlots

StatsPlots.gr()
mode = only(ARGS)
const Chains = MCMCChains.Chains
const SamplingOutputChains = MCMCChains.SamplingOutputChains

@model function commute(recorded_minutes)
    usual_minutes ~ Normal(30, 5)
    day_effects ~ MvNormal(zeros(2), I)
    recorded_minutes ~ Normal(usual_minutes + first(day_effects), 3)
    return usual_minutes + first(day_effects)
end

function same_series(a, b)
    length(a.series_list) == length(b.series_list) || return false
    return all(zip(a.series_list, b.series_list)) do (x, y)
        all(key -> isequal(x[key], y[key]), (:seriestype, :x, :y, :label))
    end
end

@testset "Named tuple and Turing workflows" begin
    values = [(x = sin(i + j),) for i = 1:100, j = 1:2]
    named = SamplingOutputChains(SamplingOutput(values))
    workflow = MCMCSerial()
    raw = sample(
        Xoshiro(42), commute(34.0), MH(), workflow, 100, 2;
        chain_type=SamplingOutputChains, thinning=2, discard_initial=3,
        save_state=true, progress=false, verbose=false,
    )
    rows = [1, 2, (4:2:100)...]
    chosen = raw[rows, [2, 1]]
    legacy = convert(Chains, chosen.output)
    @test range(legacy) == range(chosen)

    if mode == "base"
        @test_throws MethodError MCMCChains.summarystats(named)
        @test_throws MethodError MCMCChains.summarystats(chosen)
        @test_throws ErrorException StatsPlots.plot(chosen, :usual_minutes; seriestype=:traceplot)
        @test_throws MethodError StatsPlots.cornerplot(chosen)
        StatsPlots.savefig(StatsPlots.plot(legacy), "before.svg")
    else
        reference = Chains(reshape(getproperty.(values, :x), 100, 1, 2), [:x])
        @test isequal(MCMCChains.summarystats(named).nt, MCMCChains.summarystats(reference).nt)
        mixed_draws = [(x = [i, missing], y = j) for i = 1:20, j = 1:2]
        mixed = Chains(SamplingOutputChains(SamplingOutput(mixed_draws)))
        @test names(mixed) == [Symbol("x[1]"), Symbol("x[2]"), :y]
        @test isequal(Array(mixed[:, Symbol("x[2]"), :]), fill(missing, 20, 2))
        @test isequal(MCMCChains.summarystats(chosen).nt, MCMCChains.summarystats(legacy).nt)
        @test MCMCChains.quantile(chosen; q=[0.05, 0.5, 0.95]).nt ==
            MCMCChains.quantile(legacy; q=[0.05, 0.5, 0.95]).nt
        @test sprint(io -> MCMCChains.describe(io, chosen; digits=3)) ==
            sprint(io -> MCMCChains.describe(io, legacy; digits=3))
        @test occursin("SamplingOutputChains", sprint(show, MIME"text/plain"(), chosen))
        @test chosen[1, 1] === raw[1, 2]
        @test isequal(Chains(chosen).info.samplerstate, legacy.info.samplerstate)
        @test predict(Xoshiro(21), commute(missing), chosen.output).iterations == range(chosen)
        @test same_series(StatsPlots.plot(chosen), StatsPlots.plot(legacy))
        trace = StatsPlots.plot(chosen, :usual_minutes; seriestype=:traceplot)
        @test first(trace.series_list)[:x] == range(chosen)
        @test same_series(trace, StatsPlots.plot(legacy, :usual_minutes; seriestype=:traceplot))
        @test same_series(StatsPlots.cornerplot(chosen), StatsPlots.cornerplot(legacy))
        corner = StatsPlots.cornerplot(chosen)
        @test StatsPlots.cornerplot!(corner, chosen) === corner
        @test StatsPlots.cornerplot!(chosen) === corner
        StatsPlots.savefig(StatsPlots.plot(chosen), "after.svg")

        shared = named[1:2:21, :]
        baseline = MCMCChains.summarystats(shared).nt.mean[1]
        values[1, 1] = (x=1000.0,)
        @test MCMCChains.summarystats(shared).nt.mean[1] > baseline
        @test_throws ArgumentError MCMCChains.summarystats(named[Int[], :])
    end
end
