using Turing, MCMCChains, InferenceObjects, AbstractMCMC, Random, LinearAlgebra
using PosteriorStats: PosteriorStats
using AbstractMCMC: SamplingOutput
const DD = InferenceObjects.DimensionalData
const HAVE_ARVIZ = try
    @eval using ArviZ: ArviZ
    true
catch e
    println("ArviZ did not load: ", first(sprint(showerror, e), 200))
    false
end

println(
    "Julia ", VERSION,
    ", Turing ", pkgversion(Turing),
    ", DynamicPPL ", pkgversion(Turing.DynamicPPL),
    ", InferenceObjects ", pkgversion(InferenceObjects),
    ", MCMCChains ", pkgversion(MCMCChains),
    HAVE_ARVIZ ? ", ArviZ $(pkgversion(ArviZ))" : "",
)

macro t(label, ex)
    quote
        r = try
            string("ok  ", repr($(esc(ex)); context=:limit => true))
        catch e
            string("ERR ", first(sprint(showerror, e), 170))
        end
        println(rpad($(esc(label)), 44), first(replace(r, "\n" => " "), 420))
    end
end

@model function demo(y=[0.5, 1.0])
    m ~ Normal()
    s ~ truncated(Normal(), 0.1, Inf)
    x ~ MvNormal(zeros(2), I)
    return y ~ MvNormal(fill(m, 2) .+ x, s^2 * I)
end

for (label, spl) in (("NUTS", NUTS()), ("HMC", HMC(0.1, 5)), ("MH", MH()), ("SMC", SMC()), ("PG", PG(10)))
    println("\n# ", label)
    out = sample(Xoshiro(1), demo(), spl, MCMCSerial(), 200, 2; progress=false, chain_type=SamplingOutput)
    @t "stat name sets across draws" length(unique(map(d -> keys(d.stats), out.samples)))
    @t "stats of draw 1" keys(out[1, 1].stats)
    @t "stats of draw 2" keys(out[2, 1].stats)
    @t "groups" propertynames(convert(InferenceData, out))
    idata = try
        convert(InferenceData, out)
    catch
        continue
    end
    @t "posterior sizes" map(size, values(idata.posterior))
    @t "sample_stats names" Tuple(keys(idata.sample_stats))
    @t "sample_stats eltypes" map(k -> eltype(idata.sample_stats[k]), Tuple(keys(idata.sample_stats)))
    @t "NaN in sample_stats" [k for k in keys(idata.sample_stats) if any(isnan, idata.sample_stats[k])]
    @t "attrs" sort(collect(keys(InferenceObjects.attributes(idata.posterior))))
    ll = pointwise_loglikelihoods(demo(), out; factorize=true)
    @t "loo" round(PosteriorStats.loo(convert_to_inference_data(out; log_likelihood=ll)).estimates.elpd; digits=3)
    if HAVE_ARVIZ
        chn = convert(Chains, out)
        other = try
            ArviZ.from_mcmcchains(chn)
        catch e
            println("from_mcmcchains ERR ", first(sprint(showerror, e), 170))
            continue
        end
        @t "ArviZ sample_stats names" Tuple(keys(other.sample_stats))
        @t "only in ours" setdiff(keys(idata.sample_stats), keys(other.sample_stats))
        @t "only in ArviZ" setdiff(keys(other.sample_stats), keys(idata.sample_stats))
        @t "ArviZ posterior sizes" map(size, values(other.posterior))
        @t "posterior values equal" all(k -> collect(idata.posterior[k]) == collect(other.posterior[k]), keys(idata.posterior))
        @t "draw coordinate, ours and ArviZ" (collect(DD.dims(idata.posterior[:m], :draw))[1:2], collect(DD.dims(other.posterior[:m], :draw))[1:2])
    end
end
