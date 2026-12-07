using ADTypes: AutoMooncake
using AbstractPPL: AbstractPPL
using Distributions
using DynamicPPL
using Random: Xoshiro
using Test
import Mooncake, Zygote

is_head = only(ARGS) == "head"

@model function demo(y=missing)
    offset ~ Normal()
    y ~ Normal(offset, 1)
    return (; offset, y)
end

@model function local_observation()
    offset ~ Normal()
    y ~ Normal(offset, 1)
    return (; offset, y)
end

@model function two_sensors(north_data, south_data)
    north ~ to_submodel(demo(north_data))
    south ~ to_submodel(demo(south_data))
    return (; north, south)
end

@testset "Observations and fixed values" begin
    y = 2.0
    params = (; offset=0.5)
    observed = demo(y)
    @test loglikelihood(observed, params) ≈ logpdf(Normal(0.5), y)
    @test loglikelihood(condition(local_observation(), (; y)), params) ≈
        loglikelihood(observed, params)

    calibrated = fix(observed; offset=0.5)
    @test calibrated(Xoshiro(2)).offset == 0.5
    @test !haskey(rand(Xoshiro(2), calibrated), @varname(offset))
    @test haskey(rand(Xoshiro(2), unfix(calibrated, @varname(offset))), @varname(offset))

    if is_head
        observed_later = condition(demo(), (; y))
        @test loglikelihood(observed_later, params) ≈ loglikelihood(observed, params)
        for model in (observed, observed_later)
            @test condition(model; y=3.0)(Xoshiro(2)).y == 3.0
            @test haskey(rand(Xoshiro(2), decondition(model, @varname(y))), @varname(y))
        end
        northern_held_out = decondition(two_sensors(2.0, 3.0), @varname(north.y))
        draws = rand(Xoshiro(2), northern_held_out)
        @test haskey(draws, @varname(north.y))
        @test !haskey(draws, @varname(south.y))
        @test northern_held_out(Xoshiro(2)).south.y == 3.0
    end
end

function predict_temperatures(coefficients)
    predictions = similar(coefficients)
    for i in eachindex(coefficients)
        predictions[i] = 2 * coefficients[i]
    end
    return predictions
end

prediction_loss(coefficients) = sum(abs2, predict_temperatures(coefficients) .- [1.0, 2.0])

@model function mutating_model(readings)
    coefficient ~ Normal()
    predictions = predict_temperatures(fill(coefficient, length(readings)))
    for i in eachindex(readings)
        readings[i] ~ Normal(predictions[i], 1)
    end
end

@testset "Differentiating through a loop that writes to an array" begin
    x = [0.5, 2.0]
    prepared = AbstractPPL.prepare(AutoMooncake(), prediction_loss, x)
    result, grad = AbstractPPL.value_and_gradient!!(prepared, x)
    @test result ≈ 4.0
    @test grad ≈ [0.0, 8.0]
    @test_throws "Mutating arrays is not supported" Zygote.gradient(prediction_loss, x)

    ldf = AbstractPPL.prepare(mutating_model([1.0, 2.0]), [0.5]; adtype=AutoMooncake())
    value, gradient = AbstractPPL.value_and_gradient!!(ldf, [0.5])
    @test value ≈ logpdf(Normal(), 0.5) + logpdf(Normal(1), 1.0) + logpdf(Normal(1), 2.0)
    @test gradient ≈ [1.5]
end
