using AbstractMCMC: AbstractMCMC, SamplingOutput
using Distributions
using DynamicPPL
using LinearAlgebra
using MCMCChains
using Random
using Test

println("Julia ", VERSION, " | DynamicPPL main with MCMCChains #544, no Turing")
for package in (DynamicPPL, MCMCChains, AbstractMCMC)
    println("  ", nameof(package), " ", pkgversion(package))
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

t = [-1.0, -0.5, 0.0, 0.5, 1.0]
model = growth([0.1, 0.4, 0.7, 1.4, 2.2], t)
predictive = growth(fill(missing, length(t)), t)
predicted_y(draw) = [draw.params[@varname(y[i])] for i in eachindex(t)]

rng = Xoshiro(3)
as_vnt(draw) = draw isa VarNamedTuple ? draw : VarNamedTuple(draw)
draws = [as_vnt(rand(rng, model)) for _ in 1:12, _ in 1:3]
output = SamplingOutput(draws; iterations = [3, 4, 6, 9, 13, 18, 24, 31, 39, 48, 58, 69])
chain = SamplingChains(output)
selected = chain[[2, 5, 9, 12], [3, 1]]
nested = selected[[2, 4], [2]]
direct_nested = output[[5, 12], [1]]

println(rpad("convert(SamplingChains, output)", 40), something(
    try
        typeof(convert(SamplingChains, output))
    catch e
        first(Base.split(sprint(showerror, e), '\n'))
    end,
))

@testset "DynamicPPL main with SamplingChains" begin
    @testset "model operations on chain.output" begin
        @test returned(model, nested.output) == returned(model, direct_nested)
        @test logjoint(model, nested.output) == logjoint(model, direct_nested)
        from_chain = predict(Xoshiro(5), predictive, nested.output)
        from_direct = predict(Xoshiro(5), predictive, direct_nested)
        @test from_chain.iterations == range(nested) == [13, 69]
        @test map(predicted_y, from_chain.samples) == map(predicted_y, from_direct.samples)
        pointwise = pointwise_loglikelihoods(model, nested.output)
        @test pointwise.iterations == range(nested)
        @test pointwise.samples == pointwise_loglikelihoods(model, direct_nested).samples
    end

    @testset "Chains route keeps labels" begin
        numeric = convert(Chains, selected.output)
        @test range(numeric) == range(selected) == [4, 13, 39, 69]
        @test returned(model, numeric) == returned(model, selected.output)
        predictions = predict(Xoshiro(5), predictive, numeric)
        @test range(predictions) == range(selected)
        @test range(pointwise_loglikelihoods(model, numeric)) == range(selected)
        println("Chains predict labels ", range(predictions))
    end
end
