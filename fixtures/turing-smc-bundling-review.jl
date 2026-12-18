using Test, Random, Logging, Serialization, Turing
import AbstractMCMC, MCMCChains

const BASE = only(ARGS) == "base"
const DPPL = Turing.DynamicPPL
const SamplingOutput = AbstractMCMC.SamplingOutput
const Chains = MCMCChains.Chains
Turing.setprogress!(false)

@model function trip_times(observed)
    typical ~ Normal(30, 4)
    for i in eachindex(observed)
        observed[i] ~ Normal(typical, 2)
    end
end

@model function positive_support()
    x ~ Normal()
    if x < 0
        @addlogprob! -Inf
    end
end

@model function weight_model()
    weights ~ MvNormal(zeros(2), ones(2))
    return sum(weights)
end

function evidence(name, result)
    path = string(name, ".bin")
    if BASE
        serialize(path, result)
    else
        @test isequal(deserialize(path), result)
    end
end

@testset "SMC values, evidence and diagnostic columns" begin
    model = trip_times([29.0, 31.0])
    draw(chain_type; multithreaded=false) =
        sample(Xoshiro(101), model, SMC(; multithreaded), 32; chain_type)
    raw = draw(SamplingOutput)
    flex = draw(Turing.VNChain)
    chain = draw(Chains)
    particles = vec(map(d -> d.params[@varname(typical)], raw.samples))
    ess = first(raw.samples).stats.ess_per_step
    logz = first(raw.samples).stats.log_normalizing_constant
    @test particles == vec(Array(flex[:typical])) == vec(Array(chain[:typical]))
    @test vec(Array(chain[:log_normalizing_constant])) == fill(logz, 32)
    @test range(chain) == raw.iterations == 1:32
    @test length(ess) == 2
    @test all(i -> vec(Array(chain[Symbol("ess_per_step[$i]")])) == fill(ess[i], 32), 1:2)
    @test all(ismissing, raw.sampler_states)
    threaded = draw(SamplingOutput; multithreaded=true)
    @test map(d -> d.params[@varname(typical)], threaded.samples) ==
        map(d -> d.params[@varname(typical)], raw.samples)
    evidence("smc", (; particles, ess, logz))
end

struct ArrayStatsSampler <: AbstractMCMC.AbstractSampler end

function AbstractMCMC.step(
    rng::AbstractRNG, model::DPPL.Model, ::ArrayStatsSampler, width::Int=2; kwargs...
)
    params = DPPL.VarNamedTuple(; typical=30.0)
    stats = (; vector=collect(1.0:width), nested=(mean=3.0, flagged=true), weight=4.0)
    return DPPL.ParamsWithStats(params, stats), width
end

struct WeightStatsSampler <: AbstractMCMC.AbstractSampler end

function AbstractMCMC.step(
    rng::AbstractRNG, model::DPPL.Model, ::WeightStatsSampler, state::Int=0; kwargs...
)
    params = DPPL.VarNamedTuple(; weights=[0.1, 0.9])
    return DPPL.ParamsWithStats(params, (; weights=[10.0, 20.0])), state + 1
end

@testset "Scalar and structured stats with state and timing" begin
    model = trip_times([29.0])
    sampler = ArrayStatsSampler()
    chain = sample(Xoshiro(1), model, sampler, 3; chain_type=Chains,
        save_state=true, discard_initial=2, thinning=3, verbose=false)
    @test range(chain) == 3:3:9
    @test Turing.Inference.loadstate(chain) == 2
    @test haskey(chain.info, :start_time) && haskey(chain.info, :stop_time)
    @test vec(Array(chain[:weight])) == fill(4, 3)
    @test all(ismissing, chain[:vector])
    @test all(ismissing, chain[:nested])

    ensemble = sample(Xoshiro(5), model, sampler, MCMCSerial(), 3, 2;
        initial_state=[1, 2], chain_type=Chains, verbose=false)
    @test size(ensemble) == (3, 4, 2)
    @test all(ismissing, ensemble[:vector])

    model = weight_model()
    chain = sample(Xoshiro(5), model, WeightStatsSampler(), 2;
        chain_type=Chains, verbose=false)
    @test MCMCChains.names(chain, :parameters) ==
        [Symbol("weights[1]"), Symbol("weights[2]")]
    @test all(ismissing, chain[:weights])
    @test DPPL.returned(model, chain) == fill(1.0, 2, 1)
end

function divergence_messages(f)
    logger = Test.TestLogger(; min_level=Logging.Warn)
    output = with_logger(f, logger)
    warnings = [string(log.message) for log in logger.logs if
        occursin("divergent transitions", string(log.message))]
    return output, warnings
end

@testset "Divergence warnings for raw and ensemble outputs" begin
    model = positive_support()
    sampler = HMC(0.1, 5)
    for chain_type in (Any, SamplingOutput, Chains, Turing.VNChain)
        chain, warnings = divergence_messages() do
            sample(Xoshiro(42), model, sampler, 1000; chain_type)
        end
        @test length(warnings) == (BASE && chain_type === Any ? 0 : 1)
    end
    raw, warnings = divergence_messages() do
        sample(Xoshiro(42), model, sampler, MCMCThreads(), 1000, 2;
            chain_type=SamplingOutput)
    end
    counts = [count(d -> get(d.stats, :numerical_error, false), column) for
        column in eachcol(raw.samples)]
    @test all(>(0), counts)
    expected = BASE ? [counts; sum(counts)] : counts
    warned = [parse(Int, match(r"There were (\d+) divergent transitions", w)[1]) for w in warnings]
    @test sort(warned) == sort(expected)
    _, quiet = divergence_messages() do
        sample(Xoshiro(42), model, sampler, MCMCSerial(), 1000, 2;
            chain_type=Any, verbose=false)
    end
    @test isempty(quiet)
    repeated, warnings = divergence_messages() do
        sample(Xoshiro(42), model, RepeatSampler(sampler, 2), 1000; chain_type=Any)
    end
    repeated_divergences = count(draw -> get(draw.stats, :numerical_error, false), repeated)
    @test repeated_divergences > 0
    @test length(warnings) == (BASE ? 0 : 1)
    if !BASE
        @test occursin("There were $repeated_divergences divergent transitions", only(warnings))
    end
    evidence("divergences", counts)
end

const hooked_chains = Any[]
function Turing.Inference.post_sample_hook(
    chain::Union{Turing.VNChain,Chains,SamplingOutput}, ::ArrayStatsSampler; kwargs...
)
    push!(hooked_chains, chain)
    return nothing
end

@testset "Hook runs on the returned chain" begin
    model = trip_times([29.0])
    sampler = ArrayStatsSampler()
    for chain_type in (Turing.VNChain, Chains, SamplingOutput)
        for (args, calls) in (((3,), 1), ((MCMCSerial(), 3, 2), 3))
            empty!(hooked_chains)
            chain = sample(Xoshiro(7), model, sampler, args...; chain_type, verbose=false)
            @test length(hooked_chains) == calls
            @test last(hooked_chains) === chain
        end
    end
    empty!(hooked_chains)
    chain = sample(Xoshiro(7), model, RepeatSampler(sampler, 2), 3; verbose=false)
    @test only(hooked_chains) === chain
end
