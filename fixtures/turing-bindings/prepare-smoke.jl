using AbstractPPL, ADTypes, Distributions, ForwardDiff, LogDensityProblems, Random, Test, Turing
using AbstractPPL: @varname

@model function regression(hours, observed)
    base ~ Normal(20, 5)
    rate ~ Normal(2, 2)
    noise ~ LogNormal(0, 0.3)
    for i in eachindex(hours)
        observed[i] ~ Normal(base + rate * hours[i], noise)
    end
end

model = regression([0.0, 1.0, 2.0, 3.0], [20.5, 22.1, 24.4, 25.8])
result = sample(Xoshiro(2), model, NUTS(20, 0.8), 30; progress=false)
draws = map((@varname(base), @varname(rate), @varname(noise))) do name
    return vec(collect(result[name]))
end
@test all(draw -> length(draw) == 30 && all(isfinite, draw), draws)
println("posterior = ", draws)

x = [20.0, 2.0, 1.0]
if only(ARGS) == "head"
    ldf = AbstractPPL.prepare(model, x; adtype=AutoForwardDiff())
    v, g = AbstractPPL.value_and_gradient!!(ldf, x)
    @test v ≈ ldf(x)
    @test g ≈ ForwardDiff.gradient(ldf, x)
else
    ldf = Turing.DynamicPPL.LogDensityFunction(model; adtype=AutoForwardDiff())
    v, g = LogDensityProblems.logdensity_and_gradient(ldf, x)
end
println("density = ", (v, g))
