# The biopsies page's fit with ForwardDiff, with the page's own settings.
using JuliaBUGS, AbstractMCMC, AdvancedHMC, ADTypes, ForwardDiff, FlexiChains, LogDensityProblems, Random, Statistics, Logging
Logging.disable_logging(Logging.Info)
ex = JuliaBUGS.BUGSExamples.VOLUME_2.biopsies
model = JuliaBUGS.BUGSModelDef(ex.model_def)(ex.data, ex.inits)
model = JuliaBUGS.set_evaluation_mode(model, JuliaBUGS.UseAutoMarginalization())
model = JuliaBUGS.BUGSModelWithGradient(model, AutoForwardDiff())
rng = Xoshiro(7)
D = LogDensityProblems.dimension(model)
bad = count(_ -> !all(isfinite, LogDensityProblems.logdensity_and_gradient(model, 2 .* randn(rng, D))[2]), 1:200)
println("RES biopsies dimension ", D, ", gradients not finite at ", bad, " of 200 points"); flush(stdout)
Random.seed!(1)
n = 0; t0 = time()
cb(args...; kw...) = (global n += 1; n % 100 == 0 && (println("RES iteration ", n, " after ", round(time() - t0), " s"); flush(stdout)))
n_samples, n_adapts = 2000, 1000
chain = AbstractMCMC.sample(model, NUTS(0.8), n_samples; chain_type=VNChain, n_adapts=n_adapts, discard_initial=n_adapts, progress=false, callback=cb)
println("RES biopsies took ", round(time() - t0), " s")
show(stdout, MIME("text/plain"), summarystats(chain)); println()
println("REFERENCE ", ex.reference_results)
