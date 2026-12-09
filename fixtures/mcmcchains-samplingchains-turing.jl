using AbstractMCMC: AbstractMCMC, SamplingOutput
using DynamicPPL
using LinearAlgebra
using MCMCChains
using Random
using Test
using Turing

const stack = only(ARGS)
println("Julia ", VERSION, " | ", stack)
for package in (Turing, DynamicPPL, MCMCChains, AbstractMCMC)
    println("  ", nameof(package), " ", pkgversion(package))
end

function outcome(f)
    try
        return (:ok, f())
    catch e
        return (:error, typeof(e), first(Base.split(sprint(showerror, e), '\n')))
    end
end

function report(name, f)
    result = outcome(f)
    if result[1] === :ok
        value = result[2]
        shape = applicable(size, value) ? " size $(size(value))" : ""
        println(rpad(name, 64), "returns ", typeof(value).name.wrapper, shape)
    else
        println(rpad(name, 64), "throws ", result[2], ": ", result[3])
    end
    return result
end

@model function growth(y, t)
    level ~ Normal(0, 2)
    β ~ MvNormal(zeros(2), I)
    σ ~ Exponential(1)
    for i in eachindex(y)
        y[i] ~ Normal(level + β[1] * t[i] + β[2] * t[i]^2, σ)
    end
    return (; level, slope = β[1], curve = β[2])
end

@model function varying(y)
    k ~ Categorical([0.3, 0.4, 0.3])
    μ ~ filldist(Normal(0, 3), k)
    for i in eachindex(y)
        y[i] ~ Normal(sum(μ) / k, 1)
    end
    return length(μ)
end

t = [-1.0, -0.5, 0.0, 0.5, 1.0]
model = growth([0.1, 0.4, 0.7, 1.4, 2.2], t)
predictive = growth(fill(missing, length(t)), t)
predicted_y(draw) = [draw.params[@varname(y[i])] for i in eachindex(t)]

output = sample(
    Xoshiro(11), model, NUTS(30, 0.8), MCMCSerial(), 60, 3;
    chain_type = SamplingOutput, save_state = true, thinning = 2, progress = false,
)
println("output ", size(output), " ", typeof(output.samples[1, 1]).name.wrapper, " iterations ", output.iterations)

rows, cols = [3, 10, 11, 40], [3, 1]
chain = SamplingChains(output)
selected = chain[rows, cols]
nested = selected[[2, 4], [2]]
direct = output[rows, cols]
direct_nested = output[[10, 40], [1]]

function check_workflow()
    @testset "Turing workflow ($(stack))" begin
        @testset "wrapping keeps the run" begin
            @test chain.output === output
            @test range(selected) == output.iterations[rows]
            @test range(nested) == output.iterations[[10, 40]]
            @test nested[2, 1] === output[40, 1]
            @test nested[1, 1].params[@varname(β)] == output[10, 1].params[@varname(β)]
            @test length(nested[1, 1].params[@varname(β)]) == 2
            println("selected labels ", range(selected), " nested labels ", range(nested))
        end

        @testset "model operations on chain.output match direct selection" begin
            @test returned(model, selected.output) == returned(model, direct)
            @test returned(model, nested.output) ==
                  [returned(model, output[i, 1].params) for i in (10, 40), _ in 1:1]
            @test logjoint(model, nested.output) == logjoint(model, direct_nested)
            @test loglikelihood(model, nested.output) == loglikelihood(model, direct_nested)
            pointwise = pointwise_loglikelihoods(model, nested.output)
            @test pointwise.iterations == range(nested)
            @test pointwise.samples == pointwise_loglikelihoods(model, direct_nested).samples
            from_chain = predict(Xoshiro(5), predictive, nested.output)
            from_direct = predict(Xoshiro(5), predictive, direct_nested)
            @test from_chain.iterations == range(nested)
            @test map(predicted_y, from_chain.samples) == map(predicted_y, from_direct.samples)
            println("predicted y at iteration ", range(nested)[1], ": ", round.(predicted_y(from_chain[1, 1]); digits = 3))
        end

        @testset "numeric Chains for diagnostics" begin
            numeric = convert(Chains, selected.output)
            @test numeric isa Chains
            @test range(numeric) == range(selected)
            @test size(numeric, 3) == 2
            @test Set(names(numeric, :parameters)) == Set([:level, Symbol("β[1]"), Symbol("β[2]"), :σ])
            @test numeric[:level][:, 1] == [draw.params[@varname(level)] for draw in direct.samples[:, 1]]
            full = convert(Chains, output)
            stats = summarystats(full)
            @test all(isfinite, stats[:, :ess_bulk])
            println("ess_bulk ", round.(stats[:, :ess_bulk]; digits = 1), " rhat ", round.(stats[:, :rhat]; digits = 3))
            labelled = full[:, :, cols][rows, :, :]
            @test range(labelled) == range(selected)
            @test returned(model, labelled) == returned(model, direct)
            println(
                "Chains route labels: input ", range(labelled),
                ", predict ", range(predict(Xoshiro(5), predictive, labelled)),
                ", pointwise_loglikelihoods ", range(pointwise_loglikelihoods(model, labelled)),
            )
        end

        @testset "resume from a sliced chain" begin
            @test all(map(===, selected.output.sampler_states, output.sampler_states[cols]))
            resumed = sample(
                Xoshiro(9), model, NUTS(30, 0.8), MCMCSerial(), 4, 2;
                initial_state = selected.output.sampler_states, chain_type = SamplingOutput,
                progress = false,
            )
            original = sample(
                Xoshiro(9), model, NUTS(30, 0.8), MCMCSerial(), 4, 2;
                initial_state = output.sampler_states[cols], chain_type = SamplingOutput,
                progress = false,
            )
            @test map(d -> d.params[@varname(β)], resumed.samples) ==
                  map(d -> d.params[@varname(β)], original.samples)
        end

        @testset "changing dimensions" begin
            model2 = varying([1.0, 2.0, 1.5])
            output2 = sample(Xoshiro(13), model2, PG(10), 40; chain_type = SamplingOutput, progress = false)
            lengths = [length(draw.params[@varname(μ)]) for draw in output2.samples]
            @test vec(returned(model2, output2)) == vec(lengths)
            @test lengths == [draw.params[@varname(k)] for draw in output2.samples]
            println("distinct μ lengths: ", sort(unique(lengths)))
            wrapped = SamplingChains(output2)
            picked = findall(==(maximum(lengths)), vec(lengths))[1:1]
            @test length(wrapped[picked, 1][1, 1].params[@varname(μ)]) == maximum(lengths)
            report("convert(Chains, output2)", () -> convert(Chains, output2))
            converted = outcome(() -> convert(Chains, output2))
            if converted[1] === :ok
                numeric = converted[2]
                println("  converted names: ", names(numeric, :parameters))
                println("  missing entries: ", count(ismissing, Array(numeric)))
                report("returned(model2, converted Chains)", () -> returned(model2, numeric))
                again = outcome(() -> returned(model2, numeric))
                again[1] === :ok && println("  returned matches structured: ", vec(again[2]) == vec(lengths))
            end
        end
    end
end

println("\n# Routes into SamplingChains and numeric Chains")
report("convert(Chains, chain)", () -> convert(Chains, chain))
report("convert(Chains, chain.output)", () -> convert(Chains, chain.output))
report("convert(SamplingChains, output)", () -> convert(SamplingChains, output))
report("returned(model, chain)", () -> returned(model, chain))
report("predict(predictive, chain)", () -> predict(Xoshiro(1), predictive, chain))
report("sample default chain_type", () -> sample(Xoshiro(1), model, MH(), 10; progress = false))
report("sample chain_type=MCMCChains.Chains", () -> sample(Xoshiro(1), model, MH(), 10; chain_type = Chains, progress = false))
report("sample chain_type=SamplingOutput", () -> sample(Xoshiro(1), model, MH(), 10; chain_type = SamplingOutput, progress = false))
report("sample chain_type=SamplingChains", () -> sample(Xoshiro(1), model, MH(), 10; chain_type = SamplingChains, progress = false))
report(
    "sample MCMCSerial chain_type=SamplingChains",
    () -> sample(Xoshiro(1), model, MH(), MCMCSerial(), 10, 2; chain_type = SamplingChains, progress = false),
)
report("sample NUTS chain_type=SamplingChains", () -> sample(Xoshiro(1), model, NUTS(5, 0.8), 10; chain_type = SamplingChains, progress = false))
report("sample Emcee(4) chain_type=SamplingOutput", () -> sample(Xoshiro(1), model, Emcee(4), 10; chain_type = SamplingOutput, progress = false))
report("sample Emcee(4) chain_type=SamplingChains", () -> sample(Xoshiro(1), model, Emcee(4), 10; chain_type = SamplingChains, progress = false))
println()

check_workflow()
