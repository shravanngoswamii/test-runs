using DynamicPPL, Distributions, MCMCChains, AbstractMCMC, Random, Test, LinearAlgebra, Statistics
using AbstractMCMC: SamplingOutput
using DynamicPPL: ParamsWithStats, VarNamedTuple

println(
    "Julia ", VERSION,
    ", DynamicPPL ", pkgversion(DynamicPPL),
    ", MCMCChains ", pkgversion(MCMCChains),
    ", AbstractMCMC ", pkgversion(AbstractMCMC),
)

macro t(label, ex)
    quote
        r = try
            string("ok  ", repr($(esc(ex)); context=:limit => true))
        catch e
            string("ERR ", first(sprint(showerror, e), 160))
        end
        println(rpad($(esc(label)), 46), first(replace(r, "\n" => " "), 220))
    end
end

const HAS8 = isdefined(MCMCChains, :Chains2)
const FLAT = AbstractMCMC.ParamsWithStats{<:NamedTuple{(:values, :names)}}
const TAG = HAS8 ? MCMCChains.MCMCChainsTag : Nothing

@model function demo(y=[0.5, 1.0])
    m ~ Normal()
    s ~ truncated(Normal(), 0.1, Inf)
    x ~ MvNormal(zeros(2), I)
    return y ~ MvNormal(fill(m, 2) .+ x, s^2 * I)
end

function draws(n, k; stats=true, d=2)
    rng = Xoshiro(1)
    return [
        begin
            p = VarNamedTuple(; m=randn(rng), s=abs(randn(rng)) + 0.1, x=randn(rng, d))
            if stats
                ParamsWithStats(p, (; lp=-rand(rng), n_steps=3, is_accept=true))
            else
                p
            end
        end for _ in 1:n, _ in 1:k
    ]
end
one(p, s=(;)) = SamplingOutput(fill(ParamsWithStats(p, s), 2, 1); tag=TAG)
names_or(c) = names(c)
both(out) = HAS8 ? (names(Chains(out)), names(convert(Chains, out))) : names(convert(Chains, out))

out = SamplingOutput(draws(20, 3); iterations=11:2:49, tag=TAG)
plain = SamplingOutput(draws(20, 3); iterations=11:2:49)

println("\n# flat form")
@t "to_samples(FLAT) first draw" AbstractMCMC.to_samples(FLAT, out)[1, 1]
@t "to_samples(FLAT) VarNamedTuple draws" AbstractMCMC.to_samples(FLAT, SamplingOutput(draws(2, 1; stats=false)))[1, 1]

println("\n# Chains(output) against convert(Chains, output)")
@t "convert method owner" parentmodule(which(convert, (Type{Chains}, typeof(out))))
c2 = convert(Chains, out)
@t "convert: names" names(c2)
@t "convert: internals" names(c2, :internals)
@t "convert: range" range(c2)
@t "convert: info keys" keys(c2.info)
@t "convert: eltype" eltype(c2.value)
if HAS8
    c1 = Chains(out)
    @t "Chains: names" names(c1)
    @t "Chains: internals" names(c1, :internals)
    @t "Chains: range" range(c1)
    @t "Chains: info keys" keys(c1.info)
    @t "Chains: eltype" eltype(c1.value)
    @t "Chains == convert values" isequal(c1.value.data, c2.value.data)
    @t "summarystats(tagged)" isequal(summarystats(out).nt, summarystats(c1).nt)
    @t "summarystats(plain)" summarystats(plain) isa Any
end

println("\n# predict and pointwise keep the tag")
pm = demo(missing)
@t "predict tag" AbstractMCMC._tag(predict(Xoshiro(1), pm, out))
@t "predict iterations" predict(Xoshiro(1), pm, out).iterations
@t "predict sampling_stats" predict(Xoshiro(1), pm, out).sampling_stats
@t "predict include_all tag" AbstractMCMC._tag(predict(Xoshiro(1), pm, out; include_all=true))
@t "pointwise_loglikelihoods tag" AbstractMCMC._tag(pointwise_loglikelihoods(demo(), out))
@t "pointwise_logdensities tag" AbstractMCMC._tag(pointwise_logdensities(demo(), out))
@t "pointwise_prior tag" AbstractMCMC._tag(pointwise_prior_logdensities(demo(), out))
@t "predict on plain: tag" AbstractMCMC._tag(predict(Xoshiro(1), pm, plain))
if HAS8
    @t "predict isa Chains2" predict(Xoshiro(1), pm, out) isa Chains2
    @t "summarystats(predict)" summarystats(predict(Xoshiro(1), pm, out)).nt.parameters
    @t "summarystats(pointwise_loglik)" summarystats(pointwise_loglikelihoods(demo(), out)).nt.parameters
    @t "summarystats(pointwise factorize)" summarystats(pointwise_loglikelihoods(demo(), out; factorize=true)).nt.parameters
    @t "Chains(predict) names" names(Chains(predict(Xoshiro(1), pm, out)))
end

println("\n# a Chains from either path, fed back to DynamicPPL")
@t "predict(model, convert(Chains))" size(predict(Xoshiro(1), pm, c2))
@t "returned(model, convert(Chains))" size(returned(demo(), c2))
if HAS8
    @t "predict(model, Chains(out))" size(predict(Xoshiro(1), pm, c1))
    @t "returned(model, Chains(out))" size(returned(demo(), c1))
    @t "pointwise(model, Chains(out))" size(pointwise_loglikelihoods(demo(), c1))
end

println("\n# convert to non-MCMCChains targets")
struct MyChain <: AbstractMCMC.AbstractChains
    d::Any
end
AbstractMCMC.from_samples(::Type{MyChain}, d::AbstractMatrix) = MyChain(d)
@t "convert(MyChain, out)" convert(MyChain, out) isa MyChain
@t "from_samples(MyChain, out.samples)" AbstractMCMC.from_samples(MyChain, out.samples) isa MyChain
@t "convert(SamplingOutput, out)" convert(SamplingOutput, out) === out
@t "convert(typeof(out), out)" convert(typeof(out), out) === out
@t "convert(AbstractChains, out)" convert(AbstractMCMC.AbstractChains, out) === out
@t "convert(SamplingOutput{Any}, out)" typeof(convert(SamplingOutput{Any}, out)).parameters[1]

println("\n# odd draws: names from (Chains(out), convert(Chains, out)), or convert alone on MCMCChains 7")
@t "array stat" both(one(VarNamedTuple(; x=1.0), (; ess=[0.5, 0.6])))
@t "array stat: from_samples" names(AbstractMCMC.from_samples(Chains, one(VarNamedTuple(; x=1.0), (; ess=[0.5, 0.6])).samples))
@t "matrix stat" both(one(VarNamedTuple(; x=1.0), (; w=[1.0 2.0; 3.0 4.0])))
@t "NamedTuple stat" both(one(VarNamedTuple(; x=1.0), (; nt=(a=1.0, b=2.0))))
@t "String stat" both(one(VarNamedTuple(; x=1.0), (; note="a")))
@t "nothing stat" both(one(VarNamedTuple(; x=1.0), (; note=nothing)))
@t "Symbol stat" both(one(VarNamedTuple(; x=1.0), (; note=:a)))
@t "String stat + array stat" both(one(VarNamedTuple(; x=1.0), (; note="a", ess=[0.5])))
@t "missing stat" both(one(VarNamedTuple(; x=1.0), (; lp=missing)))
@t "param lp and stat lp" both(one(VarNamedTuple(; lp=1.0), (; lp=-1.0)))
@t "param v[1:2] and stat v" both(one(VarNamedTuple(; v=[3.0, 4.0]), (; v=[1.0, 2.0])))
@t "Int and Float params" both(one(VarNamedTuple(; k=3, m=0.1)))
if HAS8
    @t "Int and Float params: eltype Chains" eltype(Chains(one(VarNamedTuple(; k=3, m=0.1))).value)
    @t "Int and Float params: summarystats" summarystats(one(VarNamedTuple(; k=3, m=0.1))).nt.mean
end
@t "Int and Float params: eltype convert" eltype(convert(Chains, one(VarNamedTuple(; k=3, m=0.1))).value)
@t "missing param" both(one(VarNamedTuple(; a=missing, m=1.0)))
@t "all params missing" both(one(VarNamedTuple(; a=missing)))
@t "String param" both(one(VarNamedTuple(; s="a")))
@t "Cholesky param" both(one(VarNamedTuple(; L=cholesky([1.0 0.5; 0.5 1.0]))))
@t "nested NamedTuple param" both(one(VarNamedTuple(; z=(a=1.0, b=[2.0, 3.0]))))
@t "empty VarNamedTuple draws" both(SamplingOutput(fill(VarNamedTuple(), 2, 1); tag=TAG))
@t "zero draws" both(SamplingOutput(draws(0, 2); tag=TAG))
vary = SamplingOutput(reshape([draws(1, 1; d=1)[1], draws(1, 1; d=2)[1]], 2, 1); tag=TAG)
@t "x of length 1 then 2" both(vary)
HAS8 && @t "x of length 1 then 2: values equal" isequal(Chains(vary).value.data, convert(Chains, vary).value.data)

println("\n# each path alone")
for (label, o) in (
    ("String stat", one(VarNamedTuple(; x=1.0), (; note="a"))),
    ("param lp and stat lp", one(VarNamedTuple(; lp=1.0), (; lp=-1.0))),
    ("missing param", one(VarNamedTuple(; a=missing, m=1.0))),
    ("empty VarNamedTuple", SamplingOutput(fill(VarNamedTuple(), 2, 1); tag=TAG)),
)
    HAS8 && @t "$label: Chains" names(Chains(o))
    @t "$label: convert" names(convert(Chains, o))
end

println("\n# integer and float parameters together")
function mixed(n, k)
    rng = Xoshiro(2)
    return SamplingOutput(
        [
            ParamsWithStats(
                VarNamedTuple(; k=rand(rng, 1:5), x=randn(rng, 50)),
                (; lp=-rand(rng), n_steps=3, is_accept=true),
            ) for _ in 1:n, _ in 1:k
        ];
        tag=TAG,
    )
end
floats = SamplingOutput(draws(1000, 4; d=50); tag=TAG)
mix = mixed(1000, 4)
@t "flat values eltype, mixed" eltype(AbstractMCMC.to_samples(FLAT, mix)[1, 1].params.values)
@t "flat values eltype, floats" eltype(AbstractMCMC.to_samples(FLAT, floats)[1, 1].params.values)
@t "convert eltype, mixed" eltype(convert(Chains, mix).value)
if HAS8
    @t "Chains eltype, mixed" eltype(Chains(mix).value)
    @t "Chains eltype, floats" eltype(Chains(floats).value)
    @t "values equal, mixed" Chains(mix).value.data == convert(Chains, mix).value.data
    for (label, f) in (
        ("summarystats", summarystats), ("quantile", quantile), ("ess", ess), ("rhat", rhat), ("hpd", hpd), ("mean", mean),
    )
        f(Chains(mix)); f(convert(Chains, mix))
        @t "$label seconds, Chains(mix)" round(minimum(@elapsed(f(Chains(mix))) for _ in 1:3); digits=3)
        @t "$label seconds, convert(mix)" round(minimum(@elapsed(f(convert(Chains, mix))) for _ in 1:3); digits=3)
    end
    cm = Chains(mix)
    cc = convert(Chains, mix)
    @t "summarystats seconds, Chains built" round(minimum(@elapsed(summarystats(cm)) for _ in 1:3); digits=3)
    @t "summarystats seconds, convert built" round(minimum(@elapsed(summarystats(cc)) for _ in 1:3); digits=3)
    @t "summarystats equal" isequal(summarystats(cm).nt.mean, summarystats(cc).nt.mean)
    for col in (:mean, :std, :mcse, :ess_bulk, :ess_tail, :rhat)
        a = getproperty(summarystats(cm).nt, col)
        b = getproperty(summarystats(cc).nt, col)
        @t "summarystats $col: eltypes, max abs diff" (eltype(a), eltype(b), maximum(abs, a .- b))
    end
    @t "Chains(mix) seconds" round(minimum(@elapsed(Chains(mix)) for _ in 1:3); digits=3)
    @t "Chains(floats) seconds" round(minimum(@elapsed(Chains(floats)) for _ in 1:3); digits=3)
end

println("\n# timing, 1000 x 4 draws with a 50-vector")
big = SamplingOutput(draws(1000, 4; d=50); tag=TAG)
convert(Chains, big)
@t "convert(Chains) seconds" round(minimum(@elapsed(convert(Chains, big)) for _ in 1:3); digits=3)
if HAS8
    Chains(big)
    @t "Chains(out) seconds" round(minimum(@elapsed(Chains(big)) for _ in 1:3); digits=3)
    @t "big: values equal" isequal(Chains(big).value.data, convert(Chains, big).value.data)
end

println("\n# ambiguities")
amb = Test.detect_ambiguities(DynamicPPL, MCMCChains, AbstractMCMC; recursive=true)
ext = Base.get_extension(DynamicPPL, :DynamicPPLMCMCChainsExt)
mine = filter(amb) do (a, b)
    any(m -> parentmodule(m) in (DynamicPPL, ext), (a, b))
end
println("total ", length(amb), ", involving DynamicPPL ", length(mine))
foreach(p -> println("  ", p[1], "\n  ", p[2]), mine)
