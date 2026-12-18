using AbstractMCMC: SamplingOutput
using LinearAlgebra: I
using Logging
using MCMCChains: MCMCChains, Chains, SamplingOutputChains
using Random: Xoshiro
using Test, Turing

@model demo() = x ~ Normal()

Turing.setprogress!(false)
example = sample(demo(), MH(), MCMCSerial(), 4, 2; chain_type=SamplingOutputChains)
if only(ARGS) == "base"
    @test example isa Vector
    println("Base returns a vector for the PR example")
else
    @test example isa SamplingOutputChains
    @test size(example) == (4, 2)

    @model function calibration(observed)
        effects ~ MvNormal(zeros(2), I)
        observed ~ Normal(first(effects), 1.0)
        return effects
    end

    @model function positive_support()
        x ~ Normal()
        if x < 0
            @addlogprob! -Inf
        end
    end

    model = calibration(0.4)
    for sampler in (MH(), NUTS(5, 0.65), SMC(), Emcee(4))
        wrapped = sample(Xoshiro(15), model, sampler, 8; chain_type=SamplingOutputChains, verbose=false)
        raw = sample(Xoshiro(15), model, sampler, 8; chain_type=SamplingOutput, verbose=false)
        @test wrapped isa SamplingOutputChains
        @test size(wrapped) == size(raw)
        @test isequal(wrapped.output.samples, raw.samples)
        @test range(wrapped) == raw.iterations
    end

    for mode in (MCMCSerial(), MCMCThreads())
        draws(chain_type) = sample(
            Xoshiro(15), model, MH(), mode, 5, 2; chain_type, discard_initial=2,
            thinning=3, save_state=true, verbose=false,
        )
        wrapped = draws(SamplingOutputChains)
        raw = draws(SamplingOutput)
        @test wrapped.output.samples == raw.samples
        @test range(wrapped) == raw.iterations == 3:3:15
        @test all(!ismissing, wrapped.output.sampler_states)
        selected = wrapped[[1, 3, 4], 2]
        @test size(returned(model, selected.output)) == (3, 1)
        @test predict(Xoshiro(6), calibration(missing), selected.output).iterations == [3, 9, 12]

        function resume(chain_type, saved_state)
            return sample(
                Xoshiro(16), model, MH(), mode, 4, 2; chain_type, initial_state=saved_state,
                verbose=false,
            )
        end
        resumed = resume(SamplingOutputChains, wrapped.output.sampler_states)
        expected = resume(SamplingOutput, raw.sampler_states)
        @test resumed.output.samples == expected.samples
    end

    @test_logs min_level = Logging.Warn (:warn, r"There were \d+ divergent transitions") sample(
        Xoshiro(42), positive_support(), HMC(0.1, 5), 1000; chain_type=SamplingOutputChains,
    )
    @test sample(Xoshiro(15), model, MH(), 4; verbose=false) isa Turing.VNChain
    @test sample(Xoshiro(15), model, MH(), 4; chain_type=Chains, verbose=false) isa Chains
end
