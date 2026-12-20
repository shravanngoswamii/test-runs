using Turing, MCMCChains, AbstractMCMC, Random, LinearAlgebra
using AbstractMCMC: SamplingOutput

println(
    "Julia ", VERSION,
    ", Turing ", pkgversion(Turing),
    ", DynamicPPL ", pkgversion(Turing.DynamicPPL),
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
        println(rpad($(esc(label)), 46), first(replace(r, "\n" => " "), 260))
    end
end

const FLAT = AbstractMCMC.ParamsWithStats{<:NamedTuple{(:values, :names)}}

@model function demo(y=[0.5, 1.0])
    m ~ Normal()
    s ~ truncated(Normal(), 0.1, Inf)
    x ~ MvNormal(zeros(2), I)
    return y ~ MvNormal(fill(m, 2) .+ x, s^2 * I)
end

for (label, spl) in (("NUTS", NUTS()), ("MH", MH()), ("SMC", SMC()), ("PG", PG(10)))
    println("\n# ", label)
    @t "default chain names" names(sample(Xoshiro(1), demo(), spl, 50; progress=false))
    out = try
        sample(Xoshiro(1), demo(), spl, 50; progress=false, chain_type=SamplingOutput)
    catch e
        println("chain_type=SamplingOutput    ERR ", first(sprint(showerror, e), 160))
        continue
    end
    @t "SamplingOutput eltype" nameof(eltype(out.samples))
    @t "stats of first draw" out[1, 1].stats
    @t "convert(Chains, out) names" names(convert(Chains, out))
    @t "to_samples(FLAT) first draw" AbstractMCMC.to_samples(FLAT, out)[1, 1]
    @t "predict" size(predict(Xoshiro(1), demo([missing, missing]), out))
end
