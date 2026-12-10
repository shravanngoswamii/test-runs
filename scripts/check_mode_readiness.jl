using StableRNGs, StatsBase, Test, Turing
using LinearAlgebra: Diagonal

@model function counts(c)
    p ~ Dirichlet(3, 1.0)
    c ~ Multinomial(sum(c), p)
end

@model function measurement(y)
    p ~ Dirichlet(3, 2.0)
    bias ~ Normal(0, 2)
    y ~ Normal(p[1] + bias, 1)
end

@model positive_parameter() = x ~ Gamma(3, 2)

Turing.setprogress!(false)
revision = only(ARGS)
println("Julia ", VERSION, " | ", revision)

@testset "Mode statistics with fixed transforms" begin
    c = [3, 5, 2]
    simplex = maximum_likelihood(StableRNG(1), counts(c); fix_transforms=true)
    @test coef(simplex) ≈ c ./ sum(c) atol=1e-5
    if revision == "head"
        @test_throws ArgumentError informationmatrix(simplex)
        @test_throws ArgumentError vcov(simplex)
    else
        @test vcov(simplex) ≈ Diagonal(coef(simplex) ./ sum(c))
    end

    fixed = fix(measurement(0.8); p=[0.3, 0.5, 0.2])
    fit = maximum_a_posteriori(StableRNG(1), fixed; fix_transforms=true)
    @test string.(coefnames(fit)) == ["bias"]
    @test only(coef(fit)) ≈ 0.4 atol=1e-5
    @test only(informationmatrix(fit)) ≈ 1.25
    @test only(vcov(fit)) ≈ 0.8

    positive = maximum_a_posteriori(StableRNG(1), positive_parameter(); fix_transforms=true)
    @test only(coef(positive)) ≈ 4.0 rtol=1e-4
    @test only(informationmatrix(positive)) ≈ 1 / 8 rtol=1e-4
end
