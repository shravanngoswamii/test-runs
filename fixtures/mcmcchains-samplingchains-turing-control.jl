using AbstractMCMC: AbstractMCMC, SamplingOutput
using DynamicPPL
using LinearAlgebra
using MCMCChains
using Random
using Test
using Turing

println("Julia ", VERSION, " | normal resolver, no SamplingChains")
for package in (Turing, DynamicPPL, MCMCChains, AbstractMCMC)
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

@testset "SamplingOutput workflow without the wrapper" begin
    @test !isdefined(MCMCChains, :SamplingChains)
    output = sample(
        Xoshiro(11), model, NUTS(30, 0.8), MCMCSerial(), 60, 3;
        chain_type = SamplingOutput, save_state = true, thinning = 2, progress = false,
    )
    selected = output[[3, 10, 11, 40], [3, 1]][[2, 4], [2]]
    @test selected.iterations == output.iterations[[10, 40]]
    @test returned(model, selected) == [returned(model, output[i, 1].params) for i in (10, 40), _ in 1:1]
    @test predict(Xoshiro(5), predictive, selected).iterations == selected.iterations
    @test pointwise_loglikelihoods(model, selected).iterations == selected.iterations
    numeric = convert(Chains, selected)
    @test range(numeric) == selected.iterations
    @test all(isfinite, summarystats(convert(Chains, output))[:, :ess_bulk])
    println("selected labels ", selected.iterations)
end
