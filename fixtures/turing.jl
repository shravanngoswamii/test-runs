include("common.jl")
using Turing, InferenceObjects, MCMCDiagnosticTools, NCDatasets, PosteriorStats, Random, LinearAlgebra, SliceSampling
import AdvancedHMC, AdvancedMH
using AbstractMCMC: AbstractMCMC, SamplingOutput
for m in (AbstractMCMC, Turing.DynamicPPL, InferenceObjects, Turing); println(m, " ", pkgversion(m)); end
Turing.setprogress!(false)
@model function eight(y, σ)
    μ ~ Normal(0, 5)
    τ ~ truncated(Cauchy(0, 5); lower=0)
    θ ~ filldist(Normal(μ, τ), length(y))
    for i in eachindex(y); y[i] ~ Normal(θ[i], σ[i]); end
end
@model function mix(y)
    k ~ Categorical([0.5, 0.5]); m ~ Normal(0, 3)
    for i in eachindex(y); y[i] ~ Normal(m * k, 1); end
end
y = [28.0, 8, -3, 7, -1, 1, 18, 12]; σ = [15.0, 10, 16, 11, 9, 11, 10, 18]
e = eight(y, σ); x = mix([0.8, 1.2, 1.9])
eltypes(ds) = NamedTuple(k => eltype(ds[k]) for k in keys(ds))
mkpath("out")
for (label, file, model, spl, kw) in (
    ("NUTS", "nuts", e, NUTS(), (;)), ("NUTS, discard_adapt=false", "nuts_all", e, NUTS(), (; discard_adapt=false)), ("NUTS(0, 0.65)", "", e, NUTS(0, 0.65), (;)),
    ("HMC", "hmc", e, HMC(0.5, 10), (;)), ("HMC, num_warmup=100", "", e, HMC(0.5, 10), (; num_warmup=100)), ("HMCDA", "", e, HMCDA(100, 0.65, 1.0), (;)),
    ("MH", "", e, MH(), (;)), ("SMC", "", e, SMC(), (;)), ("PG", "", x, PG(10), (;)), ("Emcee", "", e, Emcee(24, 2.0), (;)), ("Prior", "", e, Prior(), (;)),
    ("external AdvancedHMC", "", e, externalsampler(AdvancedHMC.NUTS(0.65)), (;)), ("external RAM", "", e, externalsampler(AdvancedMH.RobustAdaptiveMetropolis()), (;)),
    ("external slice", "", e, externalsampler(RandPermGibbs(SliceSteppingOut(2.0))), (;)),
    ("Gibbs PG + HMC", "", x, Gibbs(:k => PG(10), :m => HMC(0.1, 5)), (;)), ("Gibbs NUTS + MH", "", e, Gibbs((:μ, :τ) => MH(), :θ => NUTS()), (;)),
)
    label in ("NUTS", "NUTS, discard_adapt=false", "HMC", "external slice", "Emcee") || continue
    println("\n# ", label)
    o = try
        Base.CoreLogging.with_logger(Base.CoreLogging.NullLogger()) do
            sample(Xoshiro(1), model, spl, MCMCSerial(), 300, 2; chain_type=SamplingOutput, verbose=false, kw...)
        end
    catch err
        println("sample ERR ", first(sprint(showerror, err), 300)); continue
    end
    t(() -> (length(keys(o[1, 1].stats)), length(keys(o[2, 1].stats))), "statistics in draws 1 and 2")
    t(() -> eltypes(convert(InferenceData, o).sample_stats), "sample_stats")
    d = try convert(InferenceData, o) catch; continue end
    s = d.sample_stats
    t(() -> [k => count(isnan, s[k]) for k in keys(s) if any(isnan, s[k])], "NaN entries")
    haskey(s, :diverging) && t(() -> (sum(s[:diverging]), findall(isnan, Array(s[:diverging])[:, 1])), "sum(diverging), NaN rows")
    haskey(s, :diverging) && t(() -> count(s[:diverging]), "count(diverging)")
    haskey(s, :diverging) && t(() -> size(Array(d.posterior[:μ in keys(d.posterior) ? :μ : :m])[Array(s[:diverging])]), "posterior[diverging]")
    haskey(s, :energy) && t(() -> collect(bfmi(d)), "bfmi")
    if !isempty(file)
        ll = pointwise_loglikelihoods(model, o)
        t(() -> to_netcdf(convert_to_inference_data(o; log_likelihood=ll, observed_data=(; y), library=Turing), "out/$file.nc"), "to_netcdf")
    end
end
