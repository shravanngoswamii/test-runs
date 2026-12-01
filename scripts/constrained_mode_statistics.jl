using Turing, StatsBase, LinearAlgebra, StableRNGs, Test, ForwardDiff
using Bijectors.VectorBijectors: to_linked_vec, from_linked_vec, vec_length, linked_vec_length
using DynamicPPL: DynamicPPL
using InteractiveUtils: versioninfo
versioninfo()
Turing.setprogress!(false)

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

@testset "Current main reproductions" begin
    c = [3, 5, 2]
    model = counts(c)
    mle = maximum_likelihood(StableRNG(1), model)
    p = coef(mle)
    V = (Diagonal(p) - p * p') / sum(c)
    @show p coefnames(mle) informationmatrix(mle) vcov(mle) stderror(mle) V
    @test p ≈ c / sum(c)
    @test vcov(mle) ≈ Diagonal(p / sum(c))
    @test !isapprox(vcov(mle), V)
    d = Dirichlet(3, 1.0)
    z = to_linked_vec(d)(p)
    g = from_linked_vec(d)
    H = -ForwardDiff.hessian(z -> DynamicPPL.loglikelihood(model, (; p=g(z))), z)
    J = ForwardDiff.jacobian(g, z)
    @show H J * inv(H) * J'
    @test J * inv(H) * J' ≈ V
    @test rank(V) == 2

    Y = [0.3 -1.2 0.8 0.1 -0.4; 0.5 -0.7 1.1 -0.2 0.0]
    map_est = maximum_a_posteriori(StableRNG(1), cov2(Y))
    @show coef(map_est) coefnames(map_est)
    @test_throws PosDefException informationmatrix(map_est)
end

@testset "Vector lengths" begin
    for d in (Normal(), Beta(2, 2), InverseGamma(2, 3), MvNormal(zeros(3), I),
              Dirichlet(3, 1.0), InverseWishart(5, Matrix(1.0I, 2, 2)),
              LKJ(3, 2), LKJCholesky(3, 2))
        @show typeof(d) vec_length(d) linked_vec_length(d)
    end
end
