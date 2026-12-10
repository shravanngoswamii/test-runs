using Turing, StatsBase, StableRNGs, Test
using LinearAlgebra: Diagonal, I, LAPACKException, PosDefException, SingularException, rank

Turing.setprogress!(false)
revision = only(ARGS)
println("Julia ", VERSION, " | ", revision)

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

@model latent(d) = x ~ d
@model demo_dirichlet() = x ~ Dirichlet(2 * ones(3))

@testset "Mode statistics review" begin
    c = [3, 5, 2]
    simplex = maximum_likelihood(StableRNG(1), counts(c))
    correlation = maximum_a_posteriori(StableRNG(1), latent(LKJCholesky(3, 1.0)))
    data = [0.3 -1.2 0.8 0.1 -0.4; 0.5 -0.7 1.1 -0.2 0.0]
    covariance = maximum_a_posteriori(StableRNG(1), cov2(data))
    example = maximum_a_posteriori(demo_dirichlet())
    @test coef(simplex) ≈ c ./ sum(c) atol=1e-5

    if revision == "base"
        p = coef(simplex)
        @test vcov(simplex) ≈ Diagonal(p ./ sum(c))
        @test !(vcov(simplex) ≈ (Diagonal(p) - p * p') / sum(c))
        @test rank(informationmatrix(correlation)) < length(coef(correlation))
        @test_throws Union{SingularException,LAPACKException} vcov(correlation)
        @test_throws Union{SingularException,LAPACKException} stderror(correlation)
        @test_throws PosDefException informationmatrix(covariance)
        @test informationmatrix(example) isa AbstractMatrix
    else
        detail = revision == "previous" ?
            "Cannot compute the information matrix when linking changes the number of parameters." :
            "Cannot compute the information matrix: linking changes the number of parameters, so the unlinked entries cannot be treated as independent (e.g. a `Dirichlet` simplex)."
        for fit in (simplex, correlation, covariance, example)
            for statistic in (informationmatrix, vcov, stderror, coeftable)
                @test_throws ArgumentError(detail) statistic(fit)
            end
        end
    end

    unlinked = maximum_likelihood(
        StableRNG(1), latent(Dirichlet(3, 2.0));
        link=false, initial_params=InitFromParams((x=fill(1 / 3, 3),))
    )
    @test informationmatrix(unlinked) == zeros(3, 3)

    normal = maximum_a_posteriori(StableRNG(1), latent(Normal(2, 3)))
    @test only(informationmatrix(normal)) ≈ 1 / 9
    @test only(vcov(normal)) ≈ 9
end
