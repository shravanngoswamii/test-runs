# DynamicPPL #1578: the three conversion fixes and their neighbours, run on base and head.
using Turing, DynamicPPL, MCMCChains, InferenceObjects, Random, SliceSampling, LinearAlgebra
using DimensionalData: dims, name, lookup
using AbstractMCMC: AbstractMCMC, SamplingOutput
const ParamsWithStats = DynamicPPL.ParamsWithStats

function report(tag, f)
    try
        println(tag, " => ", f())
    catch e
        println(tag, " => ERROR ", first(replace(sprint(showerror, e), '\n' => ' '), 300))
    end
end

summary_cols(c) = Tuple(sort(collect(keys(summarystats(c).nt))))
nonmissing_hash(x) = hash(map(v -> isnan(v) ? 0.0 : v, Float64.(vec(x))))
so(args...; kw...) = sample(args...; chain_type=SamplingOutput, progress=false, kw...)

@model function mixed()
    k ~ Categorical([0.5, 0.5])
    m ~ Normal()
end
@model function ints()
    k ~ Categorical([0.5, 0.5])
end
@model function boolm()
    b ~ Bernoulli(0.5)
    m ~ Normal()
end
@model function demo(y)
    x ~ Normal()
    y ~ Normal(x, 1)
end
@model function vecm(y)
    x ~ MvNormal(zeros(2), I)
    y ~ Normal(sum(x), 1)
end

# 1574: element type and ess_tail.
Random.seed!(42)
mixed_out = SamplingOutput([ParamsWithStats(InitFromPrior(), mixed()) for _ in 1:1000, _ in 1:4])
report("1574/eltype Chains", () -> eltype(Chains(mixed_out).value))
report("1574/eltype convert", () -> eltype(convert(Chains, mixed_out).value))
report("1574/summary cols", () -> summary_cols(Chains(mixed_out)))
report("1574/ess_tail m", () -> round(summarystats(Chains(mixed_out))[:m, :ess_tail]; digits=4))
report("1574/values equal convert", () -> Chains(mixed_out).value.data == convert(Chains, mixed_out).value.data)
report("1574/value hash", () -> hash(Float64.(Chains(mixed_out).value.data)))
Random.seed!(1)
ints_out = SamplingOutput([ParamsWithStats(InitFromPrior(), ints()) for _ in 1:50, _ in 1:2])
report("1574/ints eltype", () -> eltype(Chains(ints_out).value))
Random.seed!(1)
bool_out = SamplingOutput([ParamsWithStats(InitFromPrior(), boolm()) for _ in 1:50, _ in 1:2])
report("1574/bool eltype", () -> eltype(Chains(bool_out).value))
report("1574/bool values", () -> hash(Float64.(Chains(bool_out).value.data)))
empty_out = SamplingOutput([ParamsWithStats(VarNamedTuple(), (;)) for _ in 1:3, _ in 1:1])
report("1574/empty draw", () -> size(Chains(empty_out)))

# Samplers through Chains(output) and InferenceData: values unchanged, types and names.
samplers = [
    ("NUTS", () -> so(Xoshiro(1), demo(0.5), NUTS(), MCMCSerial(), 200, 2; verbose=false)),
    ("NUTS keepadapt", () -> so(Xoshiro(1), demo(0.5), NUTS(), 50; discard_adapt=false, verbose=false)),
    ("HMC", () -> so(Xoshiro(42), demo(0.5), HMC(0.5, 10), 5)),
    ("MH", () -> so(Xoshiro(1), demo(0.5), MH(), 100)),
    ("PG", () -> so(Xoshiro(1), mixed(), PG(10), 50)),
    ("Gibbs", () -> so(Xoshiro(1), mixed(), Gibbs(:k => PG(10), :m => MH()), 50)),
    ("Prior", () -> so(Xoshiro(1), demo(0.5), Prior(), 100)),
    ("Emcee", () -> so(Xoshiro(1), demo(0.5), Emcee(4), 30)),
    ("Slice", () -> so(Xoshiro(42), demo(0.5), externalsampler(RandPermGibbs(SliceSteppingOut(2.0))), 5)),
    ("SMC", () -> so(Xoshiro(1), demo(0.5), SMC(), 50)),
]
outs = Dict{String,Any}()
for (name, f) in samplers
    report("$name/run", () -> (outs[name] = f(); size(outs[name])))
    haskey(outs, name) || continue
    out = outs[name]
    report("$name/Chains", () -> begin
        c = Chains(out)
        (eltype(c.value), Tuple(names(c)), nonmissing_hash(c.value.data), typeof(range(c)))
    end)
    report("$name/convert Chains", () -> begin
        c = convert(Chains, out)
        (eltype(c.value), nonmissing_hash(c.value.data), typeof(range(c)), range(c)[1:min(3, end)])
    end)
    report("$name/idata", () -> begin
        id = convert(InferenceData, out)
        ss = hasproperty(id, :sample_stats) ? id.sample_stats : nothing
        cols = ss === nothing ? () : Tuple(sort(collect(keys(ss))))
        types = ss === nothing ? () : Tuple(k => eltype(ss[k]) for k in cols)
        (propertynames(id), types)
    end)
    report("$name/idata values", () -> begin
        id = convert(InferenceData, out)
        ss = hasproperty(id, :sample_stats) ? id.sample_stats : nothing
        p = Tuple(k => nonmissing_hash(id.posterior[k]) for k in sort(collect(keys(id.posterior))))
        s = ss === nothing ? () : Tuple(k => nonmissing_hash(ss[k]) for k in sort(collect(keys(ss))))
        (p, s)
    end)
end
report("HMC/diverging", () -> begin
    d = convert(InferenceData, outs["HMC"]).sample_stats[:diverging]
    (eltype(d), sum(d), vec(d))
end)
report("Slice/num_proposals", () -> vec(convert(InferenceData, outs["Slice"]).sample_stats[:num_proposals])[1:3])

# 1576: prior runs.
post = so(Xoshiro(42), demo(0.5), NUTS(), MCMCSerial(), 300, 2; verbose=false)
prior = so(Xoshiro(42), demo(0.5), Prior(), MCMCSerial(), 100, 3)
same_prior = so(Xoshiro(7), demo(0.5), Prior(), MCMCSerial(), 300, 2)
grp(id) = Tuple(sort(collect(propertynames(id))))
report("1576/different prior", () -> begin
    id = convert_to_inference_data(post; prior)
    (grp(id), size(id.posterior[:x]), size(id.prior[:x]), size(id.sample_stats_prior[:lp]))
end)
report("1576/prior times", () -> begin
    id = convert_to_inference_data(post; prior)
    pa = InferenceObjects.attributes(id.prior)
    qa = InferenceObjects.attributes(id.posterior)
    (pa["start_time"] == [t.start for t in prior.sampling_stats],
     qa["start_time"] == [t.start for t in post.sampling_stats])
end)
report("1576/group prior", () -> begin
    id = convert_to_inference_data(prior; group=:prior)
    (grp(id), size(id.prior[:x]), Tuple(sort(collect(keys(id.sample_stats_prior)))))
end)
report("1576/same-length prior", () -> begin
    id = convert_to_inference_data(post; prior=same_prior)
    (grp(id), nonmissing_hash(id.prior[:x]), nonmissing_hash(id.posterior[:x]),
     haskey(InferenceObjects.attributes(id.prior), "start_time"))
end)
pp = predict(Xoshiro(1), demo(missing), prior)
report("1576/prior_predictive", () -> begin
    id = convert_to_inference_data(post; prior, prior_predictive=pp)
    (grp(id), size(id.prior_predictive[:y]))
end)
report("1576/prior_predictive mismatch", () -> convert_to_inference_data(post; prior, prior_predictive=predict(Xoshiro(1), demo(missing), post)))
report("1576/loglik + observed + prior", () -> begin
    ll = pointwise_loglikelihoods(demo(0.5), post)
    id = convert_to_inference_data(post; prior, log_likelihood=ll, observed_data=(; y=0.5))
    (grp(id), size(id.log_likelihood[:y]), id.observed_data[:y])
end)
report("1576/dims + prior", () -> begin
    p2 = so(Xoshiro(1), vecm(0.5), NUTS(), 100; verbose=false)
    q2 = so(Xoshiro(1), vecm(0.5), Prior(), 40)
    id = convert_to_inference_data(p2; prior=q2, dims=(; x=[:dim]), coords=(; dim=["a", "b"]))
    (Tuple(dims(id.posterior[:x])) .|> name, Tuple(dims(id.prior[:x])) .|> name,
     collect(lookup(id.prior[:x], :dim)))
end)
report("1576/library + prior", () -> begin
    id = convert_to_inference_data(post; prior, library="Turing")
    (get(InferenceObjects.attributes(id.posterior), "inference_library", nothing),
     get(InferenceObjects.attributes(id.prior), "inference_library", nothing))
end)
report("1576/group predictions", () -> convert_to_inference_data(post; group=:predictions))
report("1576/prior as NamedTuple", () -> begin
    id = convert_to_inference_data(post; prior=(; x=randn(Xoshiro(1), 300, 2)))
    (grp(id), size(id.prior[:x]))
end)
println("DONE")
