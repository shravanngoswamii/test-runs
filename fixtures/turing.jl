include("common.jl")
using Turing, MCMCChains, AbstractMCMC, SliceSampling, Random, LinearAlgebra
using AbstractMCMC: SamplingOutput
for m in (AbstractMCMC, Turing.DynamicPPL, MCMCChains, Turing)
    println(m, " ", pkgversion(m))
end
const D = Turing.DynamicPPL
@model function mix(y)
    k ~ Categorical([0.5, 0.5])
    m ~ Normal(0, 3)
    for i in eachindex(y)
        y[i] ~ Normal(m * k, 1)
    end
end
@model function cont(y)
    m ~ Normal(0, 3)
    s ~ truncated(Normal(), 0.1, Inf)
    for i in eachindex(y)
        y[i] ~ Normal(m, s)
    end
end
y = [0.8, 1.2, 1.9]
Turing.setprogress!(false)
for (label, model, spl) in (
    ("NUTS", cont(y), NUTS()), ("MH", cont(y), MH()), ("SMC", cont(y), SMC()), ("PG", cont(y), PG(10)), ("ESS-like slice", cont(y), externalsampler(RandPermGibbs(SliceSteppingOut(2.0)))),
    ("Emcee", cont(y), Emcee(10, 2.0)), ("Prior, integer k", mix(y), Prior()), ("PG, integer k", mix(y), PG(10)), ("Gibbs, integer k", mix(y), Gibbs(:k => PG(10), :m => HMC(0.1, 5))),
)
    println("\n# ", label)
    c = try
        Base.CoreLogging.with_logger(Base.CoreLogging.NullLogger()) do
            sample(Xoshiro(1), model, spl, MCMCSerial(), 200, 2; chain_type=Chains2, verbose=false)
        end
    catch e
        println("sample ERR ", first(sprint(showerror, e), 200)); continue
    end
    t(() -> c isa Chains2, "chain_type=Chains2")
    t(() -> eltype(Chains(c).value), "eltype of Chains(output)")
    t(() -> keys(summarystats(c).nt), "summarystats columns")
    t(() -> names(Chains(c), :internals), "internals")
    t(() -> names(Chains(c)) == names(convert(Chains, c)), "names equal to convert")
    pm = model.f(Vector{Missing}(missing, 3))
    t(() -> summarystats(predict(Xoshiro(1), pm, c)).nt.parameters, "summarystats(predict)")
    t(() -> size(predict(Xoshiro(1), pm, convert(Chains, c))), "predict from convert(Chains, c)")
    t(() -> size(predict(Xoshiro(1), pm, Chains(c))), "predict from Chains(c)")
end
println("\n# SMC with the default bundler and MCMCChains.Chains")
t(() -> names(sample(Xoshiro(1), cont(y), SMC(), 50; chain_type=MCMCChains.Chains), :internals), "internals")
