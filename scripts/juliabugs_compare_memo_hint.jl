module EyeTrackingExample
import JuliaBUGS
using JuliaBUGS: @bugs
using JuliaBUGS.BUGSExamples: Example

include(joinpath(dirname(pathof(JuliaBUGS)), "BUGSExamples", "Volume_3", "02_Eye_Tracking.jl"))
end

using JuliaBUGS, LogDensityProblems, ADTypes, ForwardDiff, Statistics

function independent_def()
    return @bugs begin
        mu ~ dnorm(0, 1)
        for i in 1:N
            z[i] ~ dbern(0.4)
            y[i] ~ dnorm(mu + z[i], 1)
        end
    end
end

function coupled_def()
    return @bugs begin
        mu ~ dnorm(0, 1)
        for i in 1:N
            z[i] ~ dbern(0.4)
        end
        y ~ dnorm(mu + sum(z[:]), 1)
    end
end

function timemeasure(f, x, repetitions)
    f(x)
    timings = Float64[]
    bytes = Int[]
    for _ in 1:11
        GC.gc()
        sample = @timed for _ in 1:repetitions
            f(x)
        end
        push!(timings, sample.time / repetitions)
        push!(bytes, sample.bytes ÷ repetitions)
    end
    return (median_ms=1e3 * median(timings), bytes=median(bytes))
end

function measure_model(label, def, data, inits, repetitions)
    model = JuliaBUGS.set_evaluation_mode(
        JuliaBUGS.settrans(compile(def, data, inits), true), JuliaBUGS.UseAutoMarginalization(),
    )
    x = JuliaBUGS.getparams(model)
    grad_model = JuliaBUGS.BUGSModelWithGradient(model, AutoForwardDiff())
    value(at) = LogDensityProblems.logdensity(model, at)
    gradient(at) = LogDensityProblems.logdensity_and_gradient(grad_model, at)
    println("MODEL ", label, " nodes=", length(model.graph_evaluation_data.sorted_nodes),
        " latents=", model.marginalization_cache.n_discrete_finite, " dimension=", length(x))
    for shift in (0.0, -0.125, 0.125)
        at = x .+ shift
        v, g = gradient(at)
        plain = value(at)
        @assert isfinite(v) && isfinite(plain) && all(isfinite, g)
        println("VALUE ", label, " ", shift, " ", bitstring(plain), " ",
            bitstring(v), " ", join(bitstring.(g), ","))
    end
    println("TIMING ", label, " value ", timemeasure(value, x, repetitions))
    println("TIMING ", label, " gradient ", timemeasure(gradient, x, repetitions))
end

function hint_cost(::Type{T}) where {T}
    memo = Dict{Tuple{Int,Tuple},Tuple{T,T}}()
    sizehint!(memo, 16)
    empty!(memo)
    bytes = @allocated sizehint!(memo, 1_000_000)
    println("HINT ", T, " MiB=", bytes / 2^20)
end

hint_cost(Float64)
hint_cost(ForwardDiff.Dual{Nothing,Float64,12})
measure_model("independent_2", independent_def(), (N=2, y=[0.0, 1.0]), (mu=0.25,), 300)
measure_model("independent_12", independent_def(), (N=12, y=collect(range(0, 1; length=12))), (mu=0.25,), 100)
measure_model("coupled_8", coupled_def(), (N=8, y=3.5), (mu=0.25,), 30)
eye = EyeTrackingExample.eye_tracking
measure_model("eye_tracking", eye.model_def, eye.data,
    (A=1.0, B=1.0, theta=collect(1.0:10.0), r=fill(0.3, 10)), 1)
cervix = JuliaBUGS.BUGSExamples.VOLUME_2.cervix
measure_model("cervix", cervix.model_def, cervix.data, cervix.inits_alternative, 1)
