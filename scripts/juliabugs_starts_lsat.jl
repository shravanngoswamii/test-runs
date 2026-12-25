# LSAT with no initial values: what NUTS does from the old `randn` start, and the new error.
using JuliaBUGS, ADTypes, Mooncake, AdvancedHMC, AbstractMCMC, LogDensityProblems, Random
using JuliaBUGS.Model: BUGSModelWithGradient

ex = JuliaBUGS.BUGSExamples.VOLUME_1.lsat
Random.seed!(1)
base = JuliaBUGS.set_evaluation_mode(compile(ex.model_def, ex.data), JuliaBUGS.UseGeneratedLogDensityFunction())
model = BUGSModelWithGradient(base, AutoMooncake(; config=nothing))
d = LogDensityProblems.dimension(model)
for seed in 1:3
    old = randn(Xoshiro(seed), d)
    println("RESULT old start, log density ", LogDensityProblems.logdensity(model, old))
    seen = Any[]
    cb(rng, m, s, t, state, i; kw...) = push!(seen, (copy(t.z.θ), t.z.ℓπ.value))
    try
        AbstractMCMC.sample(Xoshiro(seed), model, NUTS(0.8), 60; n_adapts=30, progress=false, callback=cb, initial_params=old)
        println("RESULT old start, seed ", seed, ": distinct positions ", length(unique(first.(seen))), ", last log density ", last(seen)[2])
    catch e
        println("RESULT old start, seed ", seed, ": ERROR ", first(sprint(showerror, e), 200))
    end
end
t = @elapsed try
    AbstractMCMC.sample(Xoshiro(1), model, NUTS(0.8), 60; n_adapts=30, progress=false)
catch e
    println("RESULT new start: ERROR ", first(sprint(showerror, e), 250))
end
println("RESULT new start took ", round(t; digits=1), " s")
