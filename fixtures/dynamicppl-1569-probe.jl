using DynamicPPL, Distributions, InferenceObjects, AbstractMCMC, Random, LinearAlgebra, Test
using PosteriorStats: PosteriorStats
using AbstractMCMC: SamplingOutput, SamplingStats
using DynamicPPL: ParamsWithStats, VarNamedTuple
const DD = InferenceObjects.DimensionalData

println(
    "Julia ", VERSION,
    ", DynamicPPL ", pkgversion(DynamicPPL),
    ", InferenceObjects ", pkgversion(InferenceObjects),
    ", AbstractMCMC ", pkgversion(AbstractMCMC),
)

macro t(label, ex)
    quote
        r = try
            string("ok  ", repr($(esc(ex)); context=:limit => true))
        catch e
            string("ERR ", first(sprint(showerror, e), 170))
        end
        println(rpad($(esc(label)), 44), first(replace(r, "\n" => " "), 230))
    end
end

@model function demo(y=[0.5, 1.0])
    m ~ Normal()
    s ~ truncated(Normal(), 0.1, Inf)
    x ~ MvNormal(zeros(2), I)
    W ~ filldist(Normal(), 2, 3)
    return y ~ MvNormal(fill(m, 2) .+ x, s^2 * I)
end
model = demo()
rng = Xoshiro(1)
mk(n, k, stats=(; numerical_error=false, n_steps=3, hamiltonian_energy=1.5)) =
    [ParamsWithStats(InitFromPrior(), model, stats) for _ in 1:n, _ in 1:k]
draws = mk(50, 3)
times = [SamplingStats(1.0, 2.0, 1.0) for _ in 1:3]
output = SamplingOutput(draws; iterations=11:2:109, sampling_stats=times)
conv(d; kw...) = convert_to_inference_data(SamplingOutput(d); kw...)
one(p, s=(;)) = fill(ParamsWithStats(p, s), 2, 1)
dimnames(a) = map(DD.name, DD.dims(a))

println("\n# PR body example")
@t "convert(InferenceData, output)" propertynames(convert(InferenceData, output))
@t "convert_to_inference_data(output)" propertynames(convert_to_inference_data(output))

idata = try
    convert_to_inference_data(output)
catch
    nothing
end
if idata !== nothing
    post = idata.posterior
    println("\n# posterior")
    @t "variables" Tuple(keys(post))
    @t "size W" size(post[:W])
    @t "dims W" dimnames(post[:W])
    @t "dims x" dimnames(post[:x])
    @t "draw coordinate" collect(DD.dims(post[:m], :draw))[1:3]
    @t "W[2, 1] matches the draw" post[:W][2, 1, :, :] == draws[2, 1].params[@varname(W)]
    @t "x[7, 3] matches the draw" post[:x][7, 3, :] == draws[7, 3].params[@varname(x)]
    @t "attrs" sort(collect(keys(InferenceObjects.attributes(post))))
    println("\n# sample_stats")
    stats = idata.sample_stats
    @t "names" Tuple(keys(stats))
    @t "eltypes" map(k -> eltype(stats[k]), Tuple(keys(stats)))
    @t "lp matches logjoint" stats[:lp] == map(d -> d.stats.logjoint, draws)
    @t "attrs" sort(collect(keys(InferenceObjects.attributes(stats))))

    println("\n# extra groups")
    ll = pointwise_loglikelihoods(model, output; factorize=true)
    pp = predict(Xoshiro(2), demo(missing), output)
    full = convert_to_inference_data(
        output; log_likelihood=ll, posterior_predictive=pp, observed_data=(; y=[0.5, 1.0]), prior=output
    )
    @t "groups" propertynames(full)
    @t "log_likelihood y size" size(full.log_likelihood[:y])
    @t "posterior_predictive names" Tuple(keys(full.posterior_predictive))
    @t "posterior_predictive y size" size(full.posterior_predictive[:y])
    @t "prior draw coordinate" collect(DD.dims(full.prior[:m], :draw))[1:3]
    @t "unfactorized log_likelihood size" size(convert_to_inference_data(output; log_likelihood=pointwise_loglikelihoods(model, output)).log_likelihood[:y])
    @t "loo" round(PosteriorStats.loo(full).estimates.elpd; digits=3)
    raw = permutedims(stack(map(d -> d[@varname(y)], ll.samples)), (2, 3, 1))
    @t "loo from the raw array" round(PosteriorStats.loo(raw).estimates.elpd; digits=3)
    @t "dims keyword" dimnames(convert_to_inference_data(output; dims=(; W=[:row, :col])).posterior[:W])
    @t "coords keyword" collect(DD.dims(convert_to_inference_data(output; dims=(; x=[:i]), coords=(; i=[:a, :b])).posterior[:x], :i))
    @t "attrs keyword" InferenceObjects.attributes(convert_to_inference_data(output; attrs=Dict{String,Any}("who" => "me")).posterior)["who"]
    @t "group=:prior" propertynames(convert_to_inference_data(output; group=:prior))
    @t "prior from another run, 20 draws" propertynames(convert_to_inference_data(output; prior=SamplingOutput(mk(20, 3))))
    @t "prior, same size, other iterations" propertynames(convert_to_inference_data(output; prior=SamplingOutput(mk(50, 3))))
end

println("\n# other draws")
struct Tag end
@t "tagged output" propertynames(convert_to_inference_data(SamplingOutput(draws; tag=Tag)))
@t "VarNamedTuple draws" propertynames(conv(map(d -> d.params, draws)))
@t "one draw" size(conv(mk(1, 1)).posterior[:W])
@t "zero draws" propertynames(conv(mk(0, 2)))
@t "no sampling_stats: attrs" sort(collect(keys(InferenceObjects.attributes(conv(draws).posterior))))
@t "some sampling_stats missing: attrs" sort(collect(keys(InferenceObjects.attributes(convert_to_inference_data(SamplingOutput(draws; sampling_stats=[times[1], missing, times[3]])).posterior))))
@t "Int and Bool params eltypes" map(eltype, values(conv(one(VarNamedTuple(; k=3, b=true, m=0.1))).posterior))
@t "Cholesky param" propertynames(conv(one(VarNamedTuple(; L=cholesky([1.0 0.5; 0.5 1.0])))))
@t "NamedTuple param" propertynames(conv(one(VarNamedTuple(; z=(a=1.0, b=2.0)))))
@t "missing param" propertynames(conv(one(VarNamedTuple(; a=missing, m=1.0))))
@t "String stat" propertynames(conv(one(VarNamedTuple(; m=1.0), (; note="a"))))
@t "array stat" size(conv(one(VarNamedTuple(; m=1.0), (; ess=[0.5, 0.6]))).sample_stats[:ess])
@t "logjoint and lp stats" propertynames(conv(one(VarNamedTuple(; m=1.0), (; logjoint=1.0, lp=2.0))))
@t "param named draw" propertynames(conv(one(VarNamedTuple(; draw=1.0))))
@model function elementwise()
    z = Vector{Float64}(undef, 2)
    z[1] ~ Normal()
    return z[2] ~ Normal()
end
@t "z[1] and z[2] both assigned" size(conv(fill(ParamsWithStats(InitFromPrior(), elementwise()), 2, 1)).posterior[:z])
pad(T, v) = conv([ParamsWithStats(VarNamedTuple(; m=1.0), i == 1 ? (;) : NamedTuple{(:s,)}((v,))) for i in 1:3, _ in 1:1])
@t "Int stat absent from draw 1" (eltype(pad(Int, 3).sample_stats[:s]), vec(pad(Int, 3).sample_stats[:s]))
@t "Bool stat absent from draw 1" (eltype(pad(Bool, true).sample_stats[:s]), vec(pad(Bool, true).sample_stats[:s]))

println("\n# timing, 1000 x 4 draws")
big = SamplingOutput(mk(1000, 4))
try
    convert_to_inference_data(big)
catch
end
@t "seconds" round(minimum(@elapsed(convert_to_inference_data(big)) for _ in 1:3); digits=3)

println("\n# ambiguities")
amb = Test.detect_ambiguities(DynamicPPL, InferenceObjects, AbstractMCMC; recursive=true)
ext = Base.get_extension(DynamicPPL, :DynamicPPLInferenceObjectsExt)
mine = filter(p -> any(m -> parentmodule(m) in (DynamicPPL, ext), p), amb)
println("total ", length(amb), ", involving DynamicPPL ", length(mine))
foreach(p -> println("  ", p[1], "\n  ", p[2]), mine)
