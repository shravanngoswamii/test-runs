using MCMCChains, Random, Test
using AbstractMCMC: SamplingOutput, SamplingStats

rng = Xoshiro(42)
a = randn(rng, 128)
b = cumsum(randn(rng, 128))
c1 = Chains(a, [:x]; info=(start_time=0.0, stop_time=1.0))
c2 = Chains(b, [:x]; info=(start_time=1.0, stop_time=4.0))
runs = chainscat(c1, c2)
combined = summarystats(runs)
separate = summarystats(runs; append_chains=false)
independent = [summarystats(c1), summarystats(c2)]
for (i, table) in enumerate(separate)
    @show i table[:x, :rhat] independent[i][:x, :rhat]
end

function terminal(c; kwargs...)
    return sprint(io -> describe(io, c; kwargs...); context=:displaysize => (24, 140))
end

output = terminal(runs; append_chains=false)
mode = only(ARGS)
if mode == "base"
    @test all(table -> table[:x, :rhat] == combined[:x, :rhat], separate)
    @test any(i -> separate[i][:x, :rhat] != independent[i][:x, :rhat], eachindex(separate))
    @test count("ess_tail", output) == count("50.0%", output) == 1
else
    @test isequal(map(s -> s.nt, separate), map(s -> s.nt, independent))
    @test count("ess_tail", output) == count("50.0%", output) == 2
    ordered = summarystats(runs[:, :, [2, 1]]; append_chains=false, maxlag=20)
    @test isequal(map(s -> s.nt, ordered), [summarystats(c; maxlag=20).nt for c in (c2, c1)])
    untimed = setinfo(runs, (;))
    @test all(s -> ismissing(s[:x, :ess_per_sec]), summarystats(untimed; append_chains=false))
    selected = runs[:, :, 2]
    @test only(summarystats(selected; append_chains=false))[:x, :ess_per_sec] ==
        independent[2][:x, :ess_per_sec]
end

if mode == "combined"
    draws = [(x=x,) for x in hcat(a, b)]
    times = [SamplingStats(0.0, 1.0, 1.0), SamplingStats(1.0, 4.0, 3.0)]
    structured = SamplingOutputChains(SamplingOutput(draws; sampling_stats=times))
    q = [0.025, 0.5, 0.975]
    plain_tables = summarystats(runs; append_chains=false, q)
    structured_tables = summarystats(structured; append_chains=false, q)
    @test isequal(map(s -> s.nt, plain_tables), map(s -> s.nt, structured_tables))
    @test isequal(map(s -> s.nt, plain_tables), [summarystats(c; q).nt for c in (c1, c2)])
    @test count("ess_tail", terminal(structured; append_chains=false)) == 2
end
