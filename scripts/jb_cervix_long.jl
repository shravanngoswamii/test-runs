# One shorter Cervix chain, summed out, to check the published table and the run time.
using JuliaBUGS, AbstractMCMC, AdvancedHMC, ADTypes, Mooncake, FlexiChains, LogDensityProblems, Random, Statistics, Logging
Logging.disable_logging(Logging.Info)
ex = JuliaBUGS.BUGSExamples.VOLUME_2.cervix
model = JuliaBUGS.BUGSModelDef(ex.model_def)(ex.data, ex.inits)
model = JuliaBUGS.set_evaluation_mode(model, JuliaBUGS.UseAutoMarginalization())
model = JuliaBUGS.BUGSModelWithGradient(model, AutoMooncake(; config=nothing))
x = fill(0.1, LogDensityProblems.dimension(model))
LogDensityProblems.logdensity_and_gradient(model, x)
println("RES cervix gradient ", minimum(@elapsed(LogDensityProblems.logdensity_and_gradient(model, x)) for _ in 1:5), " s, dimension ", length(x)); flush(stdout)
Random.seed!(1)
n = 0; t0 = time()
cb(args...; kw...) = (global n += 1; n % 100 == 0 && (println("RES iteration ", n, " after ", round(time() - t0), " s"); flush(stdout)))
chain = AbstractMCMC.sample(model, NUTS(0.8), 700; chain_type=VNChain, n_adapts=500, discard_initial=500, progress=false, callback=cb)
println("RES cervix took ", round(time() - t0), " s")
for p in FlexiChains.parameters(chain)
    startswith(string(p), "x[") && continue
    d = vec(chain[p])
    println("POST ", p, " ", mean(d), " ", std(d))
end
println("REFERENCE ", ex.reference_results)
