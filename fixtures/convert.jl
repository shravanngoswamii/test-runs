include("common.jl")
using AbstractMCMC: AbstractMCMC, SamplingOutput, SamplingStats
using DynamicPPL, Distributions, InferenceObjects, LinearAlgebra, MCMCChains, MCMCDiagnosticTools, NCDatasets, PosteriorStats, Random
const VNT = DynamicPPL.VarNamedTuple
const PWS = DynamicPPL.ParamsWithStats
for m in (AbstractMCMC, DynamicPPL, InferenceObjects, MCMCChains, PosteriorStats, NCDatasets)
    println(m, " ", pkgversion(m))
end
Random.seed!(1)
prior(model, n, k) = SamplingOutput([PWS(InitFromPrior(), model) for _ in 1:n, _ in 1:k])
eltypes(ds) = NamedTuple(k => eltype(ds[k]) for k in keys(ds))
sizes(ds) = NamedTuple(k => size(ds[k]) for k in keys(ds))

println("\n# every TestUtils model")
for model in DynamicPPL.TestUtils.ALL_MODELS
    o = prior(model, 5, 2)
    name = string(model.f)
    t(() -> (d = convert(InferenceData, o); sum(length, values(sizes(d.posterior)) .|> prod) > 0 && sizes(d.posterior)), name)
    t(() -> begin
        d = convert(InferenceData, o); c = Chains(o)
        n = sum(k -> prod(size(d.posterior[k])[3:end]; init=1), keys(d.posterior))
        n == length(names(c, :parameters)) && sum(k -> sum(d.posterior[k]), keys(d.posterior)) ≈ sum(c.value[:, names(c, :parameters), :])
    end, "   same values as Chains")
    for fac in (true, false)
        t(() -> sizes(convert_to_inference_data(o; log_likelihood=pointwise_loglikelihoods(model, o; factorize=fac)).log_likelihood), "   log_likelihood factorize=$fac")
    end
end

println("\n# shapes")
@model lkj() = (L ~ LKJCholesky(3, 1.0); s ~ Normal())
@model ntp() = p ~ product_distribution((; a=Normal(), b=Bernoulli()))
@model wish() = (W ~ InverseWishart(4, Matrix(1.0I, 2, 2)); k ~ Categorical(3); p ~ Dirichlet(ones(3)))
@model function anyvec()
    x = Vector{Any}(undef, 2)
    for i in 1:2; x[i] ~ Normal(); end
end
@model function slices()
    x = Vector{Float64}(undef, 3)
    x[1:2] ~ MvNormal(zeros(2), I)
    x[3] ~ Normal()
end
@model function cols()
    x = Matrix{Float64}(undef, 2, 3)
    for j in 1:3; x[:, j] ~ MvNormal(zeros(2), I); end
end
@model function miss(y)
    m ~ Normal()
    for i in eachindex(y); y[i] ~ Normal(m); end
end
@model unstable() = (k ~ Categorical(2); d := k == 1 ? 0 : 0.5)
@model named() = (draw ~ Normal(); m ~ Normal())
@model named2() = (chain ~ MvNormal(zeros(2), I); m ~ Normal())
for (l, m) in ("LKJCholesky" => lkj(), "NamedTuple-valued" => ntp(), "Wishart, Categorical, Dirichlet" => wish(), "Vector{Any} container" => anyvec(),
    "x[1:2] and x[3]" => slices(), "x[:, j] columns" => cols(), "y[2] missing" => miss([1.0, missing]), "Int or Float64 by draw" => unstable(), "variable `draw`" => named(), "variable `chain`" => named2())
    o = prior(m, 50, 2)
    t(() -> (d = convert(InferenceData, o).posterior; (sizes(d), eltypes(d))), l)
    t(() -> names(Chains(o), :parameters), "   Chains(output)")
    t(() -> (f = tempname(); to_netcdf(convert(InferenceData, o), f); sizes(from_netcdf(f).posterior)), "   netcdf round trip")
end

println("\n# statistics")
st(ss...) = SamplingOutput([PWS(VNT(; x=1.0), s) for s in ss, _ in 1:1])
sstats(o) = (d = convert(InferenceData, o).sample_stats; (eltypes(d), [d[k][:, 1] |> collect for k in keys(d)]))
t(() -> sstats(st((;), (; numerical_error=false, n_steps=3), (; numerical_error=true, n_steps=7))), "absent from first draw")
t(() -> sstats(st((; a=1), (; a=0.5))), "Int in one draw, Float64 in another")
t(() -> sstats(st((;), (; a=1), (; a=0.5))), "the same, padded")
t(() -> sstats(st((; a=missing), (; a=0.5))), "`missing` in one draw")
t(() -> sstats(st((; status=:ok, lp=1.0), (; status=:ok, lp=1.0))), "Symbol statistic")
t(() -> names(Chains(st((; status=:ok, lp=1.0), (; status=:ok, lp=1.0)))), "   Chains(output)")
t(() -> sstats(st((; ess=[1.0, 2.0]), (; ess=[1.0, 2.0, 3.0]))), "array statistic of varying length")

println("\n# groups")
@model function reg(y)
    m ~ Normal()
    for i in eachindex(y); y[i] ~ Normal(m, 1); end
end
y = randn(8) .+ 0.3
post = SamplingOutput([PWS(InitFromPrior(), reg(y)) for _ in 1:200, _ in 1:2]; iterations=501:700)
pri = SamplingOutput([PWS(InitFromPrior(), reg(y)) for _ in 1:50, _ in 1:1])
pred = predict(reg(Vector{Missing}(missing, 8)), post)
ll = pointwise_loglikelihoods(reg(y), post)
full = nothing
t(() -> (global full = convert_to_inference_data(post; log_likelihood=ll, posterior_predictive=pred, observed_data=(; y)); keys(full)), "posterior, ll, predictive, observed")
t(() -> [k => sizes(full[k]) for k in keys(full)], "sizes")
t(() -> loo(full), "loo")
t(() -> summarystats(full), "summarystats")
t(() -> keys(convert_to_inference_data(post; prior=pri)), "prior of another length")
t(() -> keys(convert_to_inference_data(pri; group=:prior)), "group=:prior")
t(() -> sizes(convert_to_dataset(pri)), "convert_to_dataset(prior)")
t(() -> keys(convert_to_inference_data(post; prior=convert_to_dataset(pri))), "prior as a Dataset")
t(() -> keys(convert_to_inference_data(post; prior=(; m=randn(50, 1)))), "prior as a NamedTuple of another length")
t(() -> keys(merge(convert(InferenceData, post), InferenceData(; prior=convert_to_dataset(pri)))), "merge workaround")
t(() -> keys(convert_to_inference_data(post; prior_predictive=pred)), "prior_predictive")
t(() -> keys(convert_to_inference_data(post; log_prior=pointwise_prior_logdensities(reg(y), post))), "log_prior (in the ArviZ schema)")
t(() -> sizes(convert_to_inference_data(post; coords=(; obs=1:8), dims=(; y=[:obs]), log_likelihood=ll).log_likelihood), "dims and coords")
t(() -> convert_to_inference_data(post; library=DynamicPPL).posterior |> InferenceObjects.attributes, "library attribute")
before = deepcopy(post.samples)
convert(InferenceData, post)
t(() -> isequal([s.params for s in before], [s.params for s in post.samples]), "draws unchanged by the conversion")

println("\n# time, 1000 x 4, second call")
@model function big()
    a ~ Normal(); b ~ Normal(); c ~ Normal(); d ~ Normal(); e ~ Normal(); f ~ Normal(); g ~ Normal(); h ~ Normal()
    x ~ MvNormal(zeros(200), I)
end
o = prior(big(), 1000, 4)
secs(f) = (f(); round(@elapsed(f()); digits=3))
t(() -> secs(() -> convert(InferenceData, o)), "InferenceData seconds")
t(() -> secs(() -> Chains(o)), "Chains seconds")
