using AbstractPPL, ADTypes, Distributions, DynamicPPL, ForwardDiff, LogDensityProblems
using Mooncake, OffsetArrays, Random, Test

const LDP = LogDensityProblems
const IS_HEAD = only(ARGS) == "head"

@model function commute_model(observed)
    usual_time ~ Normal(30.0, 8.0)
    day_to_day ~ LogNormal(1.0, 0.3)
    for i in eachindex(observed)
        observed[i] ~ Normal(usual_time, day_to_day)
    end
end

@model function binary_leaf()
    risk ~ Beta(2, 3)
    return risk
end

@model function binary_study(data)
    site ~ to_submodel(binary_leaf())
    for i in eachindex(data)
        data[i] ~ Bernoulli(site)
    end
end

@model calibrated_sensor() = offset ~ Normal(1.0, 1e-17)

function report(run, name)
    try
        println(name, " = ", run())
    catch err
        println(name, " = ", typeof(err), ": ", sprint(showerror, err))
    end
end

build(model, x, density, transform; adtype=nothing) = if IS_HEAD
    AbstractPPL.prepare(model, x; density, transform, adtype)
else
    LogDensityFunction(model, density, transform; adtype)
end

@testset "Density for measured commute times" begin
    model = commute_model([26.0, 33.0, 30.0])
    expected_location_grad = -(29.0 - 30.0) / 8.0^2 +
        sum((26.0, 33.0, 30.0) .- 29.0) / 3.0^2
    for adtype in (AutoForwardDiff(), AutoMooncake())
        x = [29.0, log(3.0)]
        ldf = build(model, x, getlogjoint_internal, LinkAll(); adtype)
        @test LDP.dimension(ldf) == length(x)
        @test LDP.capabilities(ldf) isa LDP.LogDensityOrder{1}
        expected = logpdf(Normal(30.0, 8.0), 29.0) +
            logpdf(LogNormal(1.0, 0.3), 3.0) + log(3.0) +
            sum(logpdf.(Normal(29.0, 3.0), [26.0, 33.0, 30.0]))
        val, retained = LDP.logdensity_and_gradient(ldf, x)
        @test val ≈ expected
        @test retained[1] ≈ expected_location_grad
        @test retained[2] ≈ -(log(3.0) - 1.0) / 0.3^2 - 3 +
            sum(abs2, [26.0, 33.0, 30.0] .- 29.0) / 3.0^2
        snapshot = copy(retained)
        logp = IS_HEAD ? ldf : Base.Fix1(LDP.logdensity, ldf)
        b = [28.0, log(4.0)]
        if IS_HEAD
            @test logp(@view x[:]) ≈ expected
            @test ForwardDiff.gradient(logp, x) ≈ snapshot
            f_and_g = AbstractPPL.value_and_gradient!!
            v, g = f_and_g(ldf, x)
            @test v ≈ expected
            @test g ≈ snapshot
            v2, g2 = f_and_g(ldf, b)
            @test v2 ≈ logp(b)
            @test g2 ≈ ForwardDiff.gradient(logp, b)
            @test f_and_g(ldf, x)[2] ≈ snapshot
            @test_throws DimensionMismatch f_and_g(ldf, [x; 0.0])
        else
            generic = AbstractPPL.prepare(model, x)
            @test !(generic isa LogDensityFunction)
            @test_throws MethodError generic(x)
        end
        @test retained == snapshot
        println(adtype, " linked = ", (val, snapshot))
    end
end

@testset "Likelihood through a nested model" begin
    model = binary_study([1, 0, 1, 1])
    x = [0.35]
    ldf = build(model, x, getloglikelihood, UnlinkAll())
    @test LDP.dimension(ldf) == 1
    @test LDP.capabilities(ldf) isa LDP.LogDensityOrder{0}
    value = LDP.logdensity(ldf, x)
    @test value ≈ 3 * log(0.35) + log(0.65)
    if IS_HEAD
        @test ldf(x) ≈ value
        @test_throws DimensionMismatch ldf(Float64[])
        @test_throws ArgumentError AbstractPPL.value_and_gradient!!(ldf, x)
        @test_throws ArgumentError AbstractPPL.prepare(model, (; site=(; risk=0.35)))
        @test_throws DimensionMismatch AbstractPPL.prepare(model, [0.35, 0.5])
    end
    println("nested likelihood = ", value)
end

# Compare precision at the same point under the two new entry points.
sensor = calibrated_sensor()
input = [1 + big"1e-17"]
ldf = build(sensor, input, getlogjoint_internal, UnlinkAll(); adtype=AutoForwardDiff())
report("high precision value and gradient value") do
    primal = IS_HEAD ? ldf(input) : LDP.logdensity(ldf, input)
    val, grad = IS_HEAD ? AbstractPPL.value_and_gradient!!(ldf, input) :
        LDP.logdensity_and_gradient(ldf, input)
    return (primal, val, copy(grad), DynamicPPL.get_input_vector_type(ldf))
end

report("OffsetVector primal, same length") do
    x = OffsetArray([1.0], 0:0)
    return IS_HEAD ? ldf(x) : LDP.logdensity(ldf, x)
end
report("OffsetVector value and gradient, same length") do
    x = OffsetArray([1.0], 0:0)
    return IS_HEAD ? AbstractPPL.value_and_gradient!!(ldf, x) :
        LDP.logdensity_and_gradient(ldf, x)
end

@model narrow_sensor() = offset ~ Normal(1f0, 1f-7)
narrow = narrow_sensor()
query = [1.0 + 5e-8]
narrow_ldf = build(narrow, query, getlogjoint_internal, UnlinkAll(); adtype=AutoForwardDiff())
report("Float32 model at a Float64 point") do
    primal = IS_HEAD ? narrow_ldf(query) : LDP.logdensity(narrow_ldf, query)
    val, grad = IS_HEAD ? AbstractPPL.value_and_gradient!!(narrow_ldf, query) :
        LDP.logdensity_and_gradient(narrow_ldf, query)
    return (primal, val, copy(grad), DynamicPPL.get_input_vector_type(narrow_ldf))
end

if IS_HEAD
    x = OffsetArray([1.0], 0:0)
    offset_ldf = AbstractPPL.prepare(sensor, x)
    @test offset_ldf isa LogDensityFunction
    report("evaluate at the OffsetVector used at prepare") do
        return offset_ldf(x)
    end
end
