using AbstractMCMC: SamplingOutput
using DynamicPPL: ParamsWithStats, VarNamedTuple
using LinearAlgebra: I
using MCMCChains: MCMCChains, Chains, SamplingOutputChains
using Random: Xoshiro
using Test, Turing

@model function calibration(observed)
    effects ~ MvNormal(zeros(2), I)
    observed ~ Normal(first(effects), 1.0)
    return effects
end

Turing.setprogress!(false)
model = calibration(0.4)
revision = only(ARGS)
@model demo() = x ~ Normal()
example = sample(demo(), MH(), MCMCSerial(), 4, 2; chain_type=MCMCChains.SamplingOutputChains)
single = sample(
    Xoshiro(15), model, MH(), 5; chain_type=SamplingOutputChains, discard_initial=2,
    thinning=3, save_state=true, verbose=false,
)
ensemble = sample(
    Xoshiro(15), model, MH(), MCMCSerial(), 5, 2; chain_type=SamplingOutputChains,
    save_state=true, verbose=false,
)
emcee = sample(Xoshiro(15), model, Emcee(6), 4; chain_type=SamplingOutputChains, verbose=false)
if revision == "base"
    @test example isa Vector
    @test single isa Vector && ensemble isa Vector && emcee isa Vector
    println("Base falls back to raw samples for MH, MCMCSerial and Emcee")
else
    @testset "Turing returns SamplingOutputChains" begin
        @test size(example) == (4, 2)
        expected = sample(
            Xoshiro(15), model, MH(), 5; chain_type=SamplingOutput, discard_initial=2,
            thinning=3, save_state=true, verbose=false,
        )
        @test single isa SamplingOutputChains
        @test single.output.samples == expected.samples
        @test range(single) == expected.iterations == 3:3:15
        @test size(ensemble) == (5, 2)
        @test all(!ismissing, ensemble.output.sampler_states)
        threaded = sample(
            Xoshiro(15), model, MH(), MCMCThreads(), 5, 2; chain_type=SamplingOutputChains,
            save_state=true, verbose=false,
        )
        threaded_expected = sample(
            Xoshiro(15), model, MH(), MCMCThreads(), 5, 2; chain_type=SamplingOutput,
            save_state=true, verbose=false,
        )
        @test threaded.output.samples == threaded_expected.samples
        continued = sample(
            Xoshiro(41), model, MH(), 3; chain_type=SamplingOutputChains,
            initial_state=only(single.output.sampler_states), verbose=false,
        )
        continued_expected = sample(
            Xoshiro(41), model, MH(), 3; chain_type=SamplingOutput,
            initial_state=only(expected.sampler_states), verbose=false,
        )
        @test continued.output.samples == continued_expected.samples
        selected = ensemble[[1, 3, 5], 2]
        @test size(returned(model, selected.output)) == (3, 1)
        @test returned(model, selected.output)[1] == ensemble[1, 2].params[@varname(effects)]
        predicted = predict(Xoshiro(6), calibration(missing), selected.output)
        @test predicted.iterations == [1, 3, 5]

        @test size(emcee) == (4, 6)
        @test eltype(emcee.output.samples) <: ParamsWithStats
        legacy_emcee = sample(Xoshiro(15), model, Emcee(6), 4; chain_type=Chains, verbose=false)
        @test reshape(Array(legacy_emcee[Symbol(@varname(effects[1]))]), 4, 6) ==
            map(draw -> first(draw.params[@varname(effects)]), emcee.output.samples)
        @test size(sample(Xoshiro(15), model, NUTS(0, 0.65), 4; chain_type=SamplingOutputChains, verbose=false)) == (4, 1)
        @test size(sample(Xoshiro(15), model, SMC(), 8; chain_type=SamplingOutputChains, verbose=false)) == (8, 1)
        legacy = sample(Xoshiro(15), model, MH(), 5; chain_type=Chains, verbose=false)
        @test legacy isa Chains
        @test sample(Xoshiro(15), model, MH(), 5; verbose=false) isa Turing.Inference.VNChain

        warning_draw = ParamsWithStats(VarNamedTuple(), (; numerical_error=true))
        warning_chain = SamplingOutputChains(SamplingOutput(fill(warning_draw, 1, 1)))
        @test_logs (:warn, r"There were 1 divergent") Turing.Inference.post_sample_hook(
            warning_chain, NUTS(); verbose=true
        )
        @test_logs Turing.Inference.post_sample_hook(warning_chain, NUTS(); verbose=false)
    end
end
