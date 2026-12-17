using Test, Random, Turing
import AbstractMCMC, MCMCChains
const AMC = AbstractMCMC
const SO = AMC.SamplingOutput
const MODEL = Turing.DynamicPPL.Model
const BASE = only(ARGS) == "base"

@model gaussian() = x ~ Normal()
model = gaussian()
Turing.setprogress!(false)
stop(rng, model, sampler, samples, state, i; kwargs...) = i > 5

struct CountingSampler <: AMC.AbstractSampler end
struct DrawCount
    count::Int
end
struct CountResult
    count::Int
    state::Int
end
AMC.step(rng::AbstractRNG, model::MODEL, ::CountingSampler, state::Int=0; kwargs...) =
    (state + 1, state + 1)
AMC.samples(draw, model::MODEL, ::CountingSampler, n::Integer; kwargs...) = DrawCount(0)
AMC.save!!(draws::DrawCount, draw, i::Integer, model::MODEL, ::CountingSampler, n::Integer; kwargs...) =
    DrawCount(draws.count + 1)
AMC.bundle_samples(draws::DrawCount, model::MODEL, ::CountingSampler, state, ::Type{CountResult}; kwargs...) =
    CountResult(draws.count, state)

struct WalkerRuns <: AMC.AbstractChains
    shape::Tuple{Int,Int}
end
AMC.bundle_samples(
    draws::Vector{<:AbstractVector}, model::MODEL, ::Emcee, state, ::Type{WalkerRuns}; kwargs...
) = WalkerRuns((length(draws), length(first(draws))))

function outcome(f)
    try
        return f()
    catch error
        showerror(stdout, error)
        println()
        return error
    end
end

@testset "Built-in sampling and stopping" begin
    for out in (Turing.VNChain, MCMCChains.Chains, SO)
        callbacks = Int[]
        callback(rng, model, spl, draw, state, i; kwargs...) = push!(callbacks, i)
        fixed = sample(Xoshiro(9), model, MH(), 5; chain_type=out, callback,
            thinning=2, discard_initial=3, save_state=true, verbose=false)
        @test callbacks == collect(1:5)
        @test fixed isa out
        @test size(fixed, 1) == 5
        series = sample(Xoshiro(9), model, MH(), MCMCSerial(), 5, 2; chain_type=out,
            thinning=2, discard_initial=3, save_state=true, verbose=false)
        @test series isa out
        if out === SO
            @test fixed.iterations == 4:2:12
            @test size(series) == (5, 2)
            resumed = sample(Xoshiro(10), model, MH(), 5; chain_type=out,
                initial_state=only(fixed.sampler_states), save_state=true, verbose=false)
            @test size(resumed) == (5, 1)
        end
    end

    for spl in (Emcee(4), NUTS(5, 0.8), HMCDA(5, 0.8, 0.3))
        initial_params = Turing.Inference.init_strategy(spl)
        for out in (Turing.VNChain, MCMCChains.Chains)
            fixed = sample(Xoshiro(7), model, spl, 5; chain_type=out,
                save_state=true, verbose=false)
            stopping = sample(Xoshiro(7), model, spl, stop; chain_type=out,
                initial_params, save_state=true, verbose=false)
            @test fixed isa out
            @test stopping isa out
            @test size(fixed) == size(stopping)
            if !BASE || spl isa Emcee
                wrapped = (out === MCMCChains.Chains) ? (Array(fixed), Array(stopping)) :
                    (Array(fixed[:x]), Array(stopping[:x]))
                @test isequal(wrapped...)
            end
        end
    end
    draws = sample(Xoshiro(7), model, Emcee(4), 5; chain_type=SO, verbose=false)
    @test size(draws) == (BASE ? (5, 1) : (5, 4))
end

@testset "Custom sample storage and bundling" begin
    counted = outcome(() -> sample(Xoshiro(7), model, CountingSampler(), 5;
        chain_type=CountResult, verbose=false))
    if BASE
        @test counted == CountResult(5, 5)
    else
        @test counted isa ArgumentError
        @test occursin("needs `AbstractMCMC.samples`", sprint(showerror, counted))
    end

    walkers = outcome(() -> sample(Xoshiro(7), model, Emcee(4), 5;
        chain_type=WalkerRuns, verbose=false))
    if BASE
        @test walkers == WalkerRuns((5, 4))
    else
        @test walkers isa MethodError
        @test occursin("chainscat", sprint(showerror, walkers))
    end
end
