using Turing, DynamicHMC, StableRNGs, LinearAlgebra, Random, Test, TOML
using Turing: AbstractMCMC, DynamicPPL, LogDensityProblems

Turing.setprogress!(false)
Random.seed!(23)
phase = only(ARGS)
results = Dict{String,Any}("phase" => phase)
println("PHASE ", phase)
println("VERSIONS ", VERSION, " Turing=", pkgversion(Turing),
        " DynamicHMC=", pkgversion(DynamicHMC), " DynamicPPL=", pkgversion(DynamicPPL),
        " StableRNGs=", pkgversion(StableRNGs))

# Execute the exact new model and testset on each source variant.
source = read("target/test/ext/dynamichmc.jl", String)
start = findfirst("@model function counted_gaussian", source).start
stop = findlast("\nend", source).start
regression = source[start:prevind(source, stop)]
regression_passed = try
    @testset "New regression on $phase" begin
        include_string(Main, regression, "PR2922-regression.jl")
    end
    true
catch e
    e isa Test.TestSetException || rethrow()
    @assert e.fail == 1 && e.error == 0
    false
end
results["regression_passed"] = regression_passed
phase == "base" && @assert !regression_passed
phase == "head" && @assert regression_passed

counts = Int[]
for depth in (1, 10)
    evaluations = Ref(0)
    sample(StableRNG(1), counted_gaussian(evaluations),
           externalsampler(DynamicHMC.NUTS(; max_depth=depth)), 1; progress=false)
    push!(counts, evaluations[])
end
results["evaluation_counts"] = counts
println("COUNTS ", counts, " REGRESSION_PASSED ", regression_passed)

covariance = 0.95 * ones(10, 10) + 0.05I
@model gaussian() = x ~ MvNormal(zeros(10), covariance)

function snapshot(state)
    return Dict("q" => copy(state.cache.q), "logp" => state.cache.ℓq,
                "gradient" => copy(state.cache.∇ℓq),
                "metric" => vec(Matrix(state.metric.M⁻¹)), "stepsize" => state.stepsize)
end

function public_states(algorithm)
    Random.seed!(23)
    sampler = externalsampler(algorithm)
    states = Dict{String,Any}[]
    callback = (rng, model, sampler, sample, state, iteration; kwargs...) -> push!(states, snapshot(state))
    chain = sample(StableRNG(21), gaussian(), sampler, 2;
                   initial_params=InitFromParams((x=zeros(10),)), callback, progress=false,
                   save_state=true)
    @test snapshot(only(Turing.loadstate(chain))) == last(states)
    return states
end

function direct_states(algorithm)
    Random.seed!(23)
    rng = StableRNG(21)
    ldf = DynamicPPL.LogDensityFunction(gaussian(), DynamicPPL.getlogjoint_internal,
                                     DynamicPPL.LinkAll(); adtype=Turing.DEFAULT_ADTYPE)
    q = Turing.Inference.find_initial_params_ldf(rng, ldf, InitFromParams((x=zeros(10),)))
    warmup = DynamicHMC.mcmc_keep_warmup(rng, ldf, 0;
        algorithm, initialization=(; q), reporter=DynamicHMC.NoProgressReport())
    steps = DynamicHMC.mcmc_steps(warmup.sampling_logdensity, warmup.final_warmup_state)
    Q = warmup.final_warmup_state.Q
    states = Dict{String,Any}[]
    for _ in 1:2
        Q, _ = DynamicHMC.mcmc_next_step(steps, Q)
        push!(states, Dict("q" => copy(Q.q), "logp" => Q.ℓq,
                           "gradient" => copy(Q.∇ℓq),
                           "metric" => vec(Matrix(steps.H.κ.M⁻¹)), "stepsize" => steps.ϵ))
    end
    return states
end

@testset "Direct DynamicHMC reference and repeatability" begin
    for (label, algorithm) in (
        ("default", DynamicHMC.NUTS()),
        ("shallow", DynamicHMC.NUTS(; max_depth=1)),
        ("divergence", DynamicHMC.NUTS(; min_Δ=-0.01)),
    )
        actual = public_states(algorithm)
        expected = direct_states(algorithm)
        results[label] = actual
        @test actual == public_states(algorithm)
        if label == "default" || phase == "head"
            @test actual == expected
        end
        for state in actual
            @test state["logp"] ≈ logpdf(MvNormal(zeros(10), covariance), state["q"])
            @test state["gradient"] ≈ -(covariance \ state["q"])
        end
        println("REFERENCE ", label, " equal=", actual == expected,
                " metric_equal=", first(actual)["metric"] == first(expected)["metric"],
                " stepsize_equal=", first(actual)["stepsize"] == first(expected)["stepsize"])
    end
    if phase != "base"
        @test results["default"] == TOML.parsefile("base-values.toml")["default"]
    end
end
open("$phase-values.toml", "w") do io
    TOML.print(io, results)
end
