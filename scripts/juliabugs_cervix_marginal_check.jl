using JuliaBUGS, LogDensityProblems, Random, AbstractMCMC, AdvancedHMC, MCMCChains, ADTypes
using ForwardDiff, ReverseDiff

const BE = JuliaBUGS.BUGSExamples

rss() = round(Sys.maxrss() / 2^20; digits=0)

for key in (:cervix, :eye_tracking)
    ex = only(v[key] for v in values(BE.volumes()) if haskey(v, key))
    println("== $key")
    model = try
        JuliaBUGS.compile(ex.model_def, ex.data, ex.inits)
    catch err
        println("compile with inits failed: ", sprint(showerror, err))
        JuliaBUGS.compile(ex.model_def, ex.data)
    end
    m = JuliaBUGS.set_evaluation_mode(
        JuliaBUGS.settrans(model, true), JuliaBUGS.UseAutoMarginalization()
    )
    d = LogDensityProblems.dimension(m)
    x = JuliaBUGS.getparams(m)
    println("dimension $d, discrete $(m.marginalization_cache.n_discrete_finite), maxrss $(rss()) MiB")
    t = @elapsed lp = LogDensityProblems.logdensity(m, x)
    println("logdensity $lp in $(round(t; digits=3)) s, maxrss $(rss()) MiB")
    for ad in (AutoForwardDiff(), AutoReverseDiff(; compile=false))
        try
            g = JuliaBUGS.BUGSModelWithGradient(m, ad)
            LogDensityProblems.logdensity_and_gradient(g, x)
            t = @elapsed lg = LogDensityProblems.logdensity_and_gradient(g, x)
            println("$(nameof(typeof(ad))) gradient norm $(round(sum(abs2, lg[2]) |> sqrt; digits=4)) in $(round(t; digits=3)) s, maxrss $(rss()) MiB")
        catch err
            println("$(nameof(typeof(ad))) failed: ", sprint(showerror, err, catch_backtrace())[1:min(end, 3000)])
        end
    end
    g = JuliaBUGS.BUGSModelWithGradient(m, AutoForwardDiff())
    t = @elapsed chain = Base.invokelatest(
        AbstractMCMC.sample, Random.Xoshiro(42), g, NUTS(0.8), 20;
        n_adapts=10, chain_type=Chains, progress=false, initial_params=x,
    )
    println("20 NUTS draws with latent recovery in $(round(t; digits=1)) s, maxrss $(rss()) MiB")
    println(size(chain))
end
