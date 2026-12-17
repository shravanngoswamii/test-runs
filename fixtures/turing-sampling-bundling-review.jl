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

struct OffsetSampler <: AMC.AbstractSampler end
AMC.step(rng::AbstractRNG, model::MODEL, ::OffsetSampler, state::Int=0; kwargs...) =
    (state + 1, state + 1)
function AMC.bundle_samples(
    draws::Vector{Int}, model::MODEL, ::OffsetSampler, state::Int, ::Type{SO};
    stats, discard_initial, thinning, save_state=false, kwargs...
)
    return SO(reshape(draws .+ 10, :, 1);
        iterations=range(discard_initial + 1; step=thinning, length=length(draws)),
        sampling_stats=[stats], sampler_states=[save_state ? state : missing])
end

@testset "A custom SamplingOutput bundler sees the original draws once" begin
    output = sample(Xoshiro(7), model, OffsetSampler(), 3; chain_type=SO, save_state=true)
    @show vec(output.samples)
    @test vec(output.samples) == (BASE ? [11, 12, 13] : [21, 22, 23])
    @test only(output.sampler_states) == 3
end

@testset "Resume two independently initialized Emcee ensembles" begin
    previous = sample(Xoshiro(7), model, Emcee(4), MCMCSerial(), 5, 2;
        chain_type=SO, save_state=true, verbose=false)
    @show size(previous) length(previous.sampler_states)
    resume(states) = sample(Xoshiro(8), model, Emcee(4), MCMCSerial(), 5, 2;
        chain_type=SO, initial_state=states, verbose=false)
    if BASE
        @test size(resume(previous.sampler_states)) == (5, 2)
    else
        rejected = outcome(() -> resume(previous.sampler_states))
        @test rejected isa ArgumentError
        @test occursin("the length of initial_state (8) does not equal the number of chains (2)",
            sprint(showerror, rejected))
        @test previous.sampler_states[1] === previous.sampler_states[4]
        @test previous.sampler_states[5] === previous.sampler_states[8]
        @test previous.sampler_states[1] !== previous.sampler_states[5]
        @test size(resume(previous.sampler_states[1:4:end])) == (5, 8)
    end
end

@testset "Explicit adaptation in stopping-rule sampling" begin
    sampler = NUTS(0.8)
    stop_at_twelve(rng, model, sampler, samples, state, i; kwargs...) = i > 12
    initial_params = Turing.Inference.init_strategy(sampler)
    function adapt_for(nadapts)
        return sample(Xoshiro(28), model, sampler, stop_at_twelve;
            chain_type=SO, initial_params, nadapts, save_state=true, verbose=false)
    end
    adapted = adapt_for(5)
    fixed = adapt_for(0)
    step_size(chain) = Turing.Inference.getstepsize(sampler, only(chain.sampler_states))
    @show step_size(adapted) step_size(fixed) adapted.iterations
    @test step_size(adapted) != step_size(fixed)
    @test adapted.iterations == (BASE ? (1:12) : (6:17))
end
