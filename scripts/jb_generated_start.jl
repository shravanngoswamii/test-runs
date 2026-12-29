using JuliaBUGS, ADTypes, Mooncake, AbstractMCMC, AdvancedHMC, Logging, Random, FlexiChains
Logging.disable_logging(Logging.Warn)
ex = JuliaBUGS.BUGSExamples.VOLUME_2.birats
m = JuliaBUGS.BUGSModelDef(ex.model_def)(ex.data, ex.inits)
m = JuliaBUGS.set_evaluation_mode(m, JuliaBUGS.UseGeneratedLogDensityFunction())
m = JuliaBUGS.BUGSModelWithGradient(m, AutoMooncake(; config=nothing))
# A tiny step size keeps the first draw at the starting point.
c = AbstractMCMC.sample(Xoshiro(1), m, HMC(1e-12, 1), 1; chain_type=VNChain, progress=false)
println("inits ", ex.inits[Symbol("mu.beta")], " ", ex.inits[:tauC]); for p in FlexiChains.parameters(c); s = string(p); (startswith(s, "mu") || startswith(s, "tauC") || startswith(s, "beta[1,") ) && println(s, " ", c[p][1]); end
println(ex.inits.beta[1, :])
