using AbstractMCMC: SamplingOutput
using Distributions
using DynamicPPL
using MCMCChains: Chains
using Random
using Test

const is_head = only(ARGS) == "head"
println("Julia ", VERSION, " | ", only(ARGS))

@model function delivery(times)
    typical_time ~ Normal(30, 5)
    daily_variation ~ LogNormal()
    for i in eachindex(times)
        times[i] ~ Normal(typical_time, daily_variation)
    end
    return (; typical_time, daily_variation)
end

model = delivery([29.0, 33.0])
params = (; typical_time=31.0, daily_variation=2.0)
vnt = VarNamedTuple(params)
strategy = InitFromParams((; typical_time=31.0), InitFromParams((; daily_variation=2.0), nothing))
prior(result) = logpdf(Normal(30, 5), result.typical_time) +
    logpdf(LogNormal(), result.daily_variation)
likelihood(result) = sum(logpdf.(Normal(result.typical_time, result.daily_variation), [29.0, 33.0]))
joint(result) = prior(result) + likelihood(result)

function verify_evaluation(model, input, expected)
    @test logprior(model, input) ≈ prior(expected)
    @test loglikelihood(model, input) ≈ likelihood(expected)
    @test logjoint(model, input) ≈ joint(expected)
    @test returned(model, input) == expected
end

@testset "Established inputs and posterior draws" begin
    keyed_params = Dict(@varname(typical_time) => 31.0, @varname(daily_variation) => 2.0)
    for input in (params, keyed_params, vnt, DynamicPPL.ParamsWithStats(vnt, (;)))
        verify_evaluation(model, input, params)
    end
    for f in (logjoint, logprior, loglikelihood, returned)
        @test_throws ErrorException f(model, (; typical_time=31.0))
    end
    vi = last(DynamicPPL.init!!(model, VarInfo(), strategy))
    @test logjoint(model, vi) ≈ joint(params)
    @test logprior(model, vi) ≈ prior(params)
    @test loglikelihood(model, vi) ≈ likelihood(params)
    output = SamplingOutput(reshape([vnt, vnt], 2, 1))
    chain = Chains([31.0 2.0; 31.0 2.0], [:typical_time, :daily_variation])
    for draws in (output, chain)
        @test all(x -> x ≈ joint(params), logjoint(model, draws))
        @test all(x -> x ≈ prior(params), logprior(model, draws))
        @test all(x -> x ≈ likelihood(params), loglikelihood(model, draws))
        @test all(==(params), returned(model, draws))
    end
end

@testset "Direct strategies" begin
    if is_head
        @test @inferred(logjoint(model, strategy)) ≈ joint(params)
        @test @inferred(logprior(model, strategy)) ≈ prior(params)
        @test @inferred(loglikelihood(model, strategy)) ≈ likelihood(params)
        @test @inferred(returned(model, strategy)) == params
        @test (@inferred returned(model, InitFromUniform(0.0, 0.0))) ==
            (; typical_time=0.0, daily_variation=1.0)
        @test logjoint(model, InitFromUniform(0.0, 0.0)) ≈
            joint((; typical_time=0.0, daily_variation=1.0))
        @test_throws ErrorException logjoint(model, InitFromParams((; typical_time=31.0), nothing))
    else
        for input in (strategy, InitFromParams((; typical_time=31.0), InitFromPrior()))
            for f in (logjoint, logprior, loglikelihood, returned)
                @test_throws MethodError f(model, input)
            end
        end
    end
end

@testset "Prior draws and RNG" begin
    fallback = InitFromParams((; typical_time=31.0), InitFromPrior())
    function expected_draw()
        Random.seed!(8941)
        return first(DynamicPPL.init!!(model, VarInfo(), fallback))
    end
    expected = expected_draw()
    @test expected.typical_time == 31.0
    if is_head
        for (f, score) in ((logjoint, joint), (logprior, prior), (loglikelihood, likelihood))
            Random.seed!(8941)
            @test f(model, fallback) ≈ score(expected)
        end
        Random.seed!(8941)
        @test returned(model, fallback) == expected
        @test returned(model, fallback).daily_variation != expected.daily_variation
    end
end
