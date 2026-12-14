using Turing
import FlexiChains, MCMCChains
using LinearAlgebra: I
using Random: Xoshiro
using Test

@model function commute(recorded_minutes)
    usual_minutes ~ Normal(30, 5)
    day_effects ~ MvNormal(zeros(2), I)
    recorded_minutes ~ Normal(usual_minutes + first(day_effects), 3)
    return usual_minutes + first(day_effects)
end

const SEED = 42
const USUAL = @varname(usual_minutes)
const EFFECTS = @varname(day_effects)

function terminal(label, object)
    contents = sprint(show, MIME"text/plain"(), object; context=:limit=>true)
    println(label)
    for line in split(contents, '\n')
        println(first(line, min(length(line), 210)))
    end
end

# Log the actual public error without assuming that every backend raises the same type.
function expect_failure(label, f)
    failure = try
        f()
        nothing
    catch err
        err
    end
    @test failure !== nothing
    if failure !== nothing
        format = sprint(showerror, failure; context=:limit=>true)
        println(label, " => ", typeof(failure), " ", first(first(split(format, '\n')), 260))
    end
end

model = commute(34.0)
args = (model, MH(), MCMCSerial(), 150, 2)
options = (; progress=false, verbose=false, save_state=true, discard_initial=3, thinning=2)
current = sample(Xoshiro(SEED), args...; options...)
structured = sample(Xoshiro(SEED), args...; options..., chain_type=MCMCChains.SamplingOutputChains)

@test current isa VNChain
@test structured isa MCMCChains.SamplingOutputChains
@test current[USUAL] == map(draw -> draw.params[USUAL], structured.output.samples)
@test current[EFFECTS] == map(draw -> draw.params[EFFECTS], structured.output.samples)
@test collect(FlexiChains.iter_indices(current)) == collect(range(structured))

terminal("VNChain REPL display", current)
terminal("SamplingOutputChains REPL display", structured)
terminal("VNChain summary statistics", FlexiChains.summarystats(current))
expect_failure("summarystats(SamplingOutputChains)", () -> MCMCChains.summarystats(structured))
expect_failure("wrapper[@varname(usual_minutes)]", () -> structured[USUAL])
expect_failure("loadstate(SamplingOutputChains)", () -> Turing.loadstate(structured))
expect_failure("predict on the wrapper", () -> predict(Xoshiro(SEED), commute(missing), structured))
expect_failure("returned on the wrapper", () -> returned(model, structured))

predicted_vn = predict(Xoshiro(SEED), commute(missing), current)
predicted_output = predict(Xoshiro(SEED), commute(missing), structured.output)
println("Default predict VNChain keys: ", FlexiChains.parameters(predicted_vn))
println("Default predict SamplingOutput keys: ", collect(keys(first(predicted_output.samples).params)))
@test USUAL in FlexiChains.parameters(predicted_vn)
@test !haskey(first(predicted_output.samples).params, USUAL)
same_predict = predict(Xoshiro(SEED), commute(missing), structured.output; include_all=true)
@test predicted_vn[@varname(recorded_minutes)] ==
    map(draw -> draw.params[@varname(recorded_minutes)], same_predict.samples)
@test returned(model, current) == returned(model, structured.output)

sliced = structured[[1, 3, 6, 8, 9], :]
numeric = convert(MCMCChains.Chains, structured.output)
numeric_slice = convert(MCMCChains.Chains, sliced.output)
@test range(numeric_slice) == range(sliced)
@test Array(numeric[:usual_minutes]) == Array(current[USUAL])
terminal("MCMCChains.Chains summary statistics", MCMCChains.summarystats(numeric))
terminal("MCMCChains.Chains quantiles", MCMCChains.quantile(numeric))

flexi = convert(VNChain, structured.output)
@test Array(flexi[USUAL]) == Array(current[USUAL])
@test collect(FlexiChains.iter_indices(flexi)) == collect(1:150)
println("Iterations before/after conversion to VNChain: ",
    first(range(structured)), ":", last(range(structured)), " -> ",
    first(FlexiChains.iter_indices(flexi)), ":", last(FlexiChains.iter_indices(flexi)))

import StatsPlots
import CairoMakie
StatsPlots.gr()
CairoMakie.activate!()

plots_current = StatsPlots.plot(current, [USUAL, EFFECTS])
StatsPlots.savefig(plots_current, "vnchain-trace-density.svg")
expect_failure("StatsPlots.plot(SamplingOutputChains)", () -> StatsPlots.plot(structured))
expect_failure("StatsPlots.cornerplot(SamplingOutputChains)", () -> StatsPlots.cornerplot(structured))
StatsPlots.savefig(StatsPlots.cornerplot(current, [USUAL, EFFECTS]), "vnchain-corner.svg")
StatsPlots.savefig(StatsPlots.plot(numeric), "numeric-trace-density.svg")
StatsPlots.savefig(StatsPlots.cornerplot(numeric), "numeric-corner.svg")

makie_current = CairoMakie.plot(current, USUAL)
CairoMakie.save("vnchain-makie.svg", makie_current.figure)
expect_failure("Makie.plot(SamplingOutputChains)", () -> CairoMakie.plot(structured))
expect_failure("Makie.plot(Chains)", () -> CairoMakie.plot(numeric))
makie_converted = CairoMakie.plot(flexi, USUAL)
CairoMakie.save("converted-vnchain-makie.svg", makie_converted.figure)
println("Display, summary, model operations and both plotting backends compared")
