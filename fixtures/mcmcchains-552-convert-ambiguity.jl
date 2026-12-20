using AbstractMCMC
using AbstractMCMC: SamplingOutput
using DynamicPPL
using Distributions
using MCMCChains
using Random
using Test

println("AbstractMCMC ", pkgversion(AbstractMCMC), "  DynamicPPL ", pkgversion(DynamicPPL),
    "  MCMCChains ", pkgversion(MCMCChains))
println("DynamicPPLMCMCChainsExt loaded: ", Base.get_extension(DynamicPPL, :DynamicPPLMCMCChainsExt) !== nothing)

function show_case(label, f)
    r = try
        v = f()
        "OK $(typeof(v).name.name) size=$(size(v)) names=$(names(v))"
    catch e
        "$(nameof(typeof(e))): $(first(replace(sprint(showerror, e), '\n' => ' '), 600))"
    end
    println(rpad(label, 40), " => ", r)
end

@model function demo()
    x ~ Normal()
    y ~ Normal(x, 1)
end
model = demo()
Random.seed!(1)
draws = [DynamicPPL.ParamsWithStats(InitFromPrior(), model) for _ in 1:4, _ in 1:2]
dppl_output = SamplingOutput(draws; iterations=1:4)
flat_output = SamplingOutput([
    AbstractMCMC.ParamsWithStats((values=[0.5i, -i], names=[:a, :b]), (lp=-1.0i,)) for
    i in 1:3, _ in 1:1
])
println("typeof(dppl_output.samples) = ", typeof(dppl_output.samples))

println("\n## Calls")
show_case("convert(Chains, DynamicPPL output)", () -> convert(MCMCChains.Chains, dppl_output))
show_case("Chains(DynamicPPL output)", () -> MCMCChains.Chains(dppl_output))
show_case("convert(Chains, flat output)", () -> convert(MCMCChains.Chains, flat_output))
show_case("Chains(flat output)", () -> MCMCChains.Chains(flat_output))

println("\n## Methods that apply to convert(Chains, DynamicPPL output)")
for m in methods(convert, (Type{MCMCChains.Chains}, typeof(dppl_output)))
    println("  ", m)
end

println("\n## detect_ambiguities between DynamicPPL and MCMCChains, convert only")
amb = filter(Test.detect_ambiguities(DynamicPPL, MCMCChains; recursive=false)) do (m1, m2)
    m1.name === :convert && (m1.module in (DynamicPPL, MCMCChains) || m2.module in (DynamicPPL, MCMCChains))
end
println("count ", length(amb))
for (m1, m2) in amb
    println("  ", m1, "\n    vs ", m2)
end
