using Turing, StatsBase, LinearAlgebra, StableRNGs, Test, TOML, Random
using Distributions: Distributions
using DynamicPPL: DynamicPPL
Turing.setprogress!(false)
fixed = get(ENV, "EXPECT_FIX", "false") == "true"
results = Dict{String,Any}()

@model function counts(c)
    p ~ Dirichlet(3, 1.0)
    c ~ Multinomial(sum(c), p)
end
@model function cov2(Y)
    Σ ~ InverseWishart(5, Matrix(1.0I, 2, 2))
    for i in axes(Y, 2)
        Y[:, i] ~ MvNormal(zeros(2), Σ)
    end
end
struct UnlinkedNormal <: Distributions.ContinuousMultivariateDistribution end
Base.length(::UnlinkedNormal) = 2
Random.rand(rng::Random.AbstractRNG, ::UnlinkedNormal) = randn(rng, 2)
Distributions.logpdf(::UnlinkedNormal, x::AbstractVector) = -sum(abs2, x) / 2

@model latent(d) = x ~ d
@model function mixed(c, y)
    μ ~ Normal()
    p ~ Dirichlet(3, 1.0)
    c ~ Multinomial(sum(c), p)
    y ~ Normal(μ, 1)
end
@model function nested(c)
    inner ~ to_submodel(counts(c))
end
@model function observed(p, y)
    p ~ Dirichlet(3, 1.0)
    μ ~ Normal()
    y ~ Normal(μ, 1)
end
@model function product_simplex()
    x ~ product_distribution([Dirichlet(3, 2.0), Dirichlet(3, 2.0)])
end

function check_rejection(fit)
    for f in (informationmatrix, vcov, stderror, coeftable,
              m -> coeftable(m; numerrors_warnonly=false))
        @test_throws "different linked and unlinked vector lengths" f(fit)
    end
end

@testset "Public workflows" begin
    c = [3, 5, 2]
    Y = [0.3 -1.2 0.8 0.1 -0.4; 0.5 -0.7 1.1 -0.2 0.0]
    for (name, model, estimator) in (
        ("counts", counts(c), maximum_likelihood),
        ("matrix", cov2(Y), maximum_a_posteriori),
        ("mixed", mixed(c, 0.7), maximum_likelihood),
        ("nested", nested(c), maximum_likelihood),
        ("product", product_simplex(), maximum_a_posteriori),
    )
        fit = estimator(StableRNG(1), model)
        results[name] = Dict("coef"=>coef(fit), "names"=>string.(coefnames(fit)),
                             "lp"=>fit.lp, "loglikelihood"=>loglikelihood(fit))
        @test length(coef(fit)) == length(coefnames(fit))
        fixed && check_rejection(fit)
    end

    # link=false still needs the check. A constant likelihood leaves the valid initial point unchanged.
    unlinked = maximum_likelihood(StableRNG(1), latent(Dirichlet(3, 2.0));
                                 link=false, initial_params=(x=fill(1/3, 3),))
    @test !unlinked.linked
    fixed && check_rejection(unlinked)

    for d in (Normal(2, 3), Beta(2, 3), InverseGamma(3, 2), MvNormal([1.0, 2.0], [2.0 0.4; 0.4 1.0]))
        fit = maximum_a_posteriori(StableRNG(1), latent(d))
        info = informationmatrix(fit)
        @test all(isfinite, info)
        @test vcov(fit) ≈ inv(info)
        @test coeftable(fit) isa StatsBase.CoefTable
        results[string(typeof(d))] = Dict("coef"=>coef(fit), "information"=>vec(info),
                                          "covariance"=>vec(vcov(fit)))
    end
    custom = maximum_a_posteriori(StableRNG(1), latent(UnlinkedNormal()); link=false)
    @test informationmatrix(custom) ≈ Matrix(1.0I, 2, 2)

    # An observed simplex variable is not a coefficient.
    fit = maximum_likelihood(StableRNG(1), observed([0.3, 0.5, 0.2], 0.7))
    @test informationmatrix(fit) ≈ ones(1, 1)
end
open(fixed ? "head-values.toml" : "base-values.toml", "w") do io
    TOML.print(io, results)
end
if fixed
    @test results == TOML.parsefile("base-values.toml")
end
