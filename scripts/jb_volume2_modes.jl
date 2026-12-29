# Gradient times in graph and generated mode, then one chain in generated mode.
using JuliaBUGS, AbstractMCMC, AdvancedHMC, ADTypes, Mooncake, FlexiChains, LogDensityProblems, Random, Statistics, Logging
Logging.disable_logging(Logging.Info)
key = Symbol(KEY)
ex = getproperty(JuliaBUGS.BUGSExamples.VOLUME_2, key)
def = JuliaBUGS.BUGSModelDef(ex.model_def)
model = def(ex.data, ex.inits)
gen = JuliaBUGS.set_evaluation_mode(model, JuliaBUGS.UseGeneratedLogDensityFunction())
println("RES ", key, " generated function: ", !isnothing(gen.log_density_computation_function))
grads = map((model, gen)) do m
    BUGS = JuliaBUGS.BUGSModelWithGradient(m, AutoMooncake(; config=nothing))
    x = JuliaBUGS.getparams(m)
    l, g = LogDensityProblems.logdensity_and_gradient(BUGS, x)
    t = minimum(@elapsed(LogDensityProblems.logdensity_and_gradient(BUGS, x)) for _ in 1:20)
    println("RES ", key, " ", nameof(typeof(m.evaluation_mode)), " log density ", l, " gradient norm ", sqrt(sum(abs2, g)), " time ", round(1e3t; digits=3), " ms"); flush(stdout)
    BUGS
end
Random.seed!(1)
t = @elapsed chain = AbstractMCMC.sample(grads[2], NUTS(0.8), 2000; chain_type=VNChain, n_adapts=1000, discard_initial=1000, progress=false)
println("RES ", key, " generated chain took ", round(t; digits=1), " s"); flush(stdout)
ref = ex.reference_results
sm = summarystats(chain)
show(stdout, MIME("text/plain"), sm); println()
println("REFERENCE ", ref)
for p in FlexiChains.parameters(chain)
    s = string(p)
    startswith(s, "true") && continue
    v = [Float64(first(x)) for x in vec(chain[p]) if x isa Union{Real,AbstractArray}]
    println("POST ", s, " ", vec(chain[p])[1] isa AbstractArray ? (mean(vec(chain[p])), std(vec(chain[p]))) : (mean(v), std(v)))
end
