using Test, Random, Logging, Serialization, Turing
import AbstractMCMC, MCMCChains

const REVISION = only(ARGS)
const DPPL = Turing.DynamicPPL
const SamplingOutput = AbstractMCMC.SamplingOutput
Turing.setprogress!(false)

@model function trip_times(observed)
    typical ~ Normal(30, 4)
    observed ~ Normal(typical, 2)
end

stop(rng, model, sampler, samples, state, i; kwargs...) = i > 5

@testset "Emcee stopping rule from the original review" begin
    sampler = Emcee(4)
    initial_params = Turing.Inference.init_strategy(sampler)
    for chain_type in (Turing.VNChain, MCMCChains.Chains)
        results = try
            sample(
                Xoshiro(7), trip_times(29.0), sampler, stop;
                initial_params, chain_type, verbose=false,
            )
        catch error
            REVISION == "first" || rethrow()
            @show error
            error
        end
        @show REVISION chain_type typeof(results)
        if REVISION == "first"
            @test results isa Union{MethodError,Vector{<:AbstractVector}}
        else
            @test results isa chain_type
            @test size(results, 1) == 5
            @test size(results, chain_type === MCMCChains.Chains ? 3 : 2) == 4
        end
    end
end

if REVISION != "first"
    @testset "NUTS stopping rule with and without a checkpoint" begin
        model = trip_times(29.0)
        saved = sample(
            Xoshiro(4), model, NUTS(5, 0.8), 5;
            chain_type=SamplingOutput, save_state=true, verbose=false,
        )
        sampler = NUTS()
        initial_params = Turing.Inference.init_strategy(sampler)
        stopping_sample(; kwargs...) = sample(
            Xoshiro(5), model, sampler, stop;
            initial_params, chain_type=SamplingOutput, verbose=false, kwargs...,
        )
        if REVISION == "base"
            @test stopping_sample().iterations == 1:5
        else
            @test_throws "needs `nadapts`" stopping_sample()
        end
        resumed = stopping_sample(; initial_state=only(saved.sampler_states))
        @test resumed.iterations == 1:5
    end

    @testset "Threaded posterior sampling and held-out prediction" begin
        model = trip_times(29.0)
        held_out = trip_times(missing)
        function workflow()
            output = sample(
                Xoshiro(12), model, MH(), MCMCThreads(), 8, 2;
                chain_type=SamplingOutput, discard_initial=3, thinning=2,
                save_state=true, verbose=false,
            )
            prediction = DPPL.predict(Xoshiro(13), held_out, output)
            @test size(output) == size(prediction) == (8, 2)
            @test prediction.iterations == output.iterations == 4:2:18
            @test length(output.sampler_states) == 2
            typical = map(draw -> draw.params[@varname(typical)], output.samples)
            observed = map(draw -> draw.params[@varname(observed)], prediction.samples)
            return (; typical, observed, labels=collect(prediction.iterations))
        end
        results = workflow()
        @test workflow() == results
        if REVISION == "base"
            serialize("paired-sampling-recheck.bin", results)
        else
            @test deserialize("paired-sampling-recheck.bin") == results
        end
    end

    @model function positive_support()
        x ~ Normal()
        if x < 0
            @addlogprob! -Inf
        end
    end

    @testset "Divergence warnings for SamplingOutput" begin
        runs = map((true, false)) do verbose
            logger = Test.TestLogger(; min_level=Logging.Warn)
            output = with_logger(logger) do
                sample(
                    Xoshiro(42), positive_support(), HMC(0.1, 5), 1000;
                    chain_type=SamplingOutput, verbose,
                )
            end
            divergences = count(draw -> get(draw.stats, :numerical_error, false), output.samples)
            warnings = filter(log -> occursin("divergent transitions", string(log.message)), logger.logs)
            @show REVISION verbose divergences length(warnings)
            @test divergences > 0
            @test length(warnings) == (REVISION == "head" && verbose ? 1 : 0)
            if !isempty(warnings)
                @test occursin("There were $divergences divergent transitions", string(only(warnings).message))
            end
            return divergences
        end
        @test first(runs) == last(runs)
    end
end
