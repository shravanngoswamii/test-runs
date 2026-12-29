# Fit one Volume 2 example with the recipe of its docs page and compare with its reference results.
using JuliaBUGS, AbstractMCMC, AdvancedHMC, ADTypes, Mooncake, FlexiChains, MCMCChains, Random, Statistics

key = Symbol(ENV["EXAMPLE"])
example = JuliaBUGS.BUGSExamples.VOLUME_2[key]
model_def = JuliaBUGS.BUGSModelDef(example.model_def)
discrete = key in (:biopsies, :eyes, :hearts, :cervix)
n_samples, n_adapts = 2000, 1000

function build()
    discrete || return model_def(example.data, example.inits; adtype=AutoMooncake(; config=nothing))
    model = model_def(example.data, example.inits)
    model = JuliaBUGS.set_evaluation_mode(model, JuliaBUGS.UseAutoMarginalization())
    return JuliaBUGS.BUGSModelWithGradient(model, AutoMooncake(; config=nothing))
end

Random.seed!(1)
model = build()
chains = map(1:3) do i
    t = @elapsed chain = AbstractMCMC.sample(
        model, NUTS(0.8), n_samples;
        chain_type=VNChain, n_adapts=n_adapts, discard_initial=n_adapts, progress=false,
    )
    println("chain ", i, " took ", round(t; digits=1), " s, divergences ",
        sum(chain[FlexiChains.Extra(:numerical_error)]))
    flush(stdout)
    i == 1 && show(stdout, MIME("text/plain"), summarystats(chain))
    println()
    MCMCChains.Chains(chain)
end
all = chainscat(chains...)
s = summarystats(all)
println("names: ", first(names(all, :parameters), 60))
stat(k, n) = s[k, n]
squash(n) = replace(string(n), " " => "")
lookup = Dict(squash(n) => n for n in names(all, :parameters))
if example.reference_results !== nothing
    for (n, ref) in pairs(example.reference_results)
        k = get(lookup, squash(n), nothing)
        k === nothing && (println("MISSING ", n); continue)
        m, sd, r, ess = stat(k, :mean), stat(k, :std), stat(k, :rhat), stat(k, :ess_bulk)
        println(rpad("REF " * string(n), 22), " mean ", rpad(round(m; sigdigits=4), 10), " ref ", rpad(ref.mean, 10),
            " std ", rpad(round(sd; sigdigits=4), 10), " ref ", rpad(ref.std, 10),
            " off by ", rpad(round((m - ref.mean) / sd; digits=2), 6), " sd, ratio ", rpad(round(sd / ref.std; digits=2), 5),
            " rhat ", round(r; digits=3), " ess ", round(Int, ess))
    end
end
