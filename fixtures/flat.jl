# AbstractMCMC's flat form, as samplers emit it and as DynamicPPL converts to it.
include("common.jl")
using AbstractMCMC, AdvancedMH, Distributions, DynamicPPL, LinearAlgebra, MCMCChains, Random, Test
using AbstractMCMC: SamplingOutput
using DynamicPPL: VarNamedTuple, ParamsWithStats
for m in (AbstractMCMC, DynamicPPL, MCMCChains, AdvancedMH)
    println(m, " ", pkgversion(m))
end
const FLAT = AbstractMCMC.ParamsWithStats{<:NamedTuple{(:values, :names)}}

println("\n# a sampler that emits flat draws")
amh = sample(Xoshiro(1), DensityModel(θ -> logpdf(MvNormal(zeros(2), I), θ)), RWMH(MvNormal(zeros(2), I)), 200;
    param_names=["μ", "σ"], chain_type=SamplingOutput, progress=false)
t(() -> amh[1, 1], "AdvancedMH draw")
t(() -> amh[1, 1].params.names === amh[2, 1].params.names, "AdvancedMH draws share one names vector")
t(() -> AbstractMCMC.to_samples(FLAT, amh)[1, 1] === amh[1, 1], "already flat: passed through")
t(() -> collect(pairs(amh[1, 1])), "pairs")
t(() -> names(Chains(amh)), "Chains(output)")

println("\n# the same model in DynamicPPL")
@model function demo(y=[0.5, 1.0])
    m ~ Normal()
    x ~ MvNormal(zeros(2), I)
    return y ~ MvNormal(fill(m, 2) .+ x, I)
end
tagged(d; kw...) = SamplingOutput(d; tag=MCMCChains.MCMCChainsTag, kw...)
prior(model, n, k) = [ParamsWithStats(InitFromPrior(), model) for _ in 1:n, _ in 1:k]
Random.seed!(1)
out = tagged(prior(demo(), 100, 2); iterations=11:2:209)
f = AbstractMCMC.to_samples(FLAT, out)
t(() -> f[1, 1], "DynamicPPL draw")
t(() -> collect(pairs(f[1, 1])), "pairs")
t(() -> f[1, 1].params.names === f[2, 1].params.names, "DynamicPPL draws share one names vector")
t(() -> range(Chains(out[3:7, 2])), "Chains of a selection: range")
t(() -> isequal(Chains(out[3:7, [2, 1]]).value.data, convert(Chains, out[3:7, [2, 1]]).value.data), "Chains of a selection: values")

println("\n# every TestUtils model: Chains(output) against convert(Chains, output)")
for model in DynamicPPL.TestUtils.ALL_MODELS
    o = tagged(prior(model, 20, 2))
    r = try
        a, b = Chains(o), convert(Chains, o)
        string("names ", names(a) == names(b), " values ", isequal(a.value.data, b.value.data), " eltypes ", eltype(a.value), " ", eltype(b.value),
            " returned ", returned(model, o) isa Matrix, " pointwise ", pointwise_loglikelihoods(model, o) isa Chains2,
            " summary ", try summarystats(o); true catch e; sprint(showerror, e)[1:60] end)
    catch e
        "ERR " * first(sprint(showerror, e), 150)
    end
    println(rpad(string(model.f), 50), r)
end

println("\n# values other than plain floats")
@model function shapes()
    k ~ Categorical([0.5, 0.5])
    w ~ InverseWishart(4, Matrix(1.0I, 2, 2))
    c ~ LKJCholesky(2, 1.0)
    p ~ product_distribution((; a=Normal(), b=Bernoulli(), v=MvNormal(zeros(2), I)))
    return d ~ Dirichlet(ones(3))
end
o = tagged(prior(shapes(), 100, 2))
t(() -> names(Chains(o), :parameters) == names(convert(Chains, o), :parameters), "shapes: names")
t(() -> (eltype(Chains(o).value), eltype(convert(Chains, o).value)), "shapes: eltypes")
@model function tracked()
    x ~ Normal()
    return label := x > 0 ? "pos" : "neg"
end
o = tagged(prior(tracked(), 10, 1))
t(() -> names(Chains(o)), "`:=` holding a String: Chains")
t(() -> names(convert(Chains, o)), "`:=` holding a String: convert")

println("\n# an integer and a float parameter, 1000 x 4")
@model function mixed()
    k ~ Categorical([0.3, 0.7])
    m ~ Normal()
    return x ~ MvNormal(zeros(3), I)
end
o = tagged(prior(mixed(), 1000, 4))
t(() -> AbstractMCMC.to_samples(FLAT, o)[1, 1].params, "flat params")
a, b = Chains(o), convert(Chains, o)
t(() -> (eltype(a.value), eltype(b.value)), "eltypes, Chains and convert")
t(() -> keys(summarystats(a).nt), "summary columns, Chains")
t(() -> keys(summarystats(b).nt), "summary columns, convert")
t(() -> keys(summarystats(o).nt), "summary columns, Chains2")
o2 = tagged([AbstractMCMC.ParamsWithStats((k=rand(1:2), m=randn()), (;)) for _ in 1:1000, _ in 1:4])
t(() -> summarystats(o2), "control: AbstractMCMC draw, structured")
e = tagged([AbstractMCMC.ParamsWithStats((values=Real[rand(1:2), randn()], names=[:k, :m]), (;)) for _ in 1:1000, _ in 1:4])
t(() -> (eltype(Chains(e).value), keys(summarystats(e).nt)), "control: hand-made flat Real[] draws")

println("\n# a long SMC run: 1000 draws sharing 1000 step statistics")
ess_per_step = rand(1000)
smc = tagged([ParamsWithStats(VarNamedTuple(; m=randn(), x=randn(3)), (; logz=-1.0, ess_per_step)) for _ in 1:1000, _ in 1:1])
secs(f) = (f(); round(minimum(@elapsed(f()) for _ in 1:3); digits=3))
t(() -> secs(() -> AbstractMCMC.from_samples(Chains, smc.samples)), "from_samples seconds")
t(() -> secs(() -> convert(Chains, smc)), "convert seconds")
t(() -> secs(() -> Chains(smc)), "Chains seconds")
t(() -> secs(() -> summarystats(smc)), "summarystats(Chains2) seconds")

println("\n# statistics that are not real")
o = tagged([ParamsWithStats(VarNamedTuple(; x=randn()), (; lp=-1.0, status=:ok, msg="fine", mix=[1.0, "a"], n=missing)) for _ in 1:20, _ in 1:2])
t(() -> AbstractMCMC.to_samples(FLAT, o)[1, 1].stats, "flat stats")
t(() -> (names(Chains(o)), eltype(Chains(o).value)), "Chains")
t(() -> (names(convert(Chains, o)), eltype(convert(Chains, o).value)), "convert")
t(() -> summarystats(o).nt.parameters, "summarystats(Chains2)")
t(() -> summarystats(convert(Chains, o)).nt.parameters, "summarystats(convert)")
t(() -> AbstractMCMC.to_samples(FLAT, tagged([ParamsWithStats(VarNamedTuple(; x=randn(), s="a"), (;)) for _ in 1:2, _ in 1:1])), "a String parameter")
t(() -> typeof(convert(SamplingOutput{Any}, o)), "widening convert")
