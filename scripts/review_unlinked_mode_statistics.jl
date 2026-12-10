using Turing, StatsBase, StableRNGs, Test, Random
using LinearAlgebra: I
import Distributions
Turing.setprogress!(false)
proposed = only(ARGS) == "proposed"
println("Julia ", VERSION, " | ", only(ARGS))

struct NoLinkMv <: Distributions.ContinuousMultivariateDistribution end
Base.length(::NoLinkMv) = 3
Distributions._logpdf(::NoLinkMv, x::AbstractVector{<:Real}) = -sum(abs2, x) / 2
Distributions._rand!(rng::AbstractRNG, ::NoLinkMv, x::AbstractVector{<:Real}) =
    randn!(rng, x)

@model latent(d) = x ~ d
@model function separate()
    p ~ Dirichlet(3, 2.0)
    z ~ NoLinkMv()
end
@model function observed(p)
    p ~ Dirichlet(3, 2.0)
    x ~ Normal()
end
@model function counted(counter)
    counter[] += 1
    x ~ Normal()
end

@testset "Unlinked mode statistics" begin
    p = fill(1 / 3, 3)
    z = zeros(3)
    tied = Dirichlet(3, 2.0)
    known = MvNormal(z, Matrix(1.0I, 3, 3))
    bare = maximum_a_posteriori(
        StableRNG(1), latent(tied); link=false, initial_params=InitFromParams((x=p,))
    )
    split = maximum_a_posteriori(
        StableRNG(1), separate(); link=false, initial_params=InitFromParams((p=p, z=z))
    )
    known_product = maximum_a_posteriori(
        StableRNG(1), latent(product_distribution(tied, known));
        link=false, initial_params=InitFromParams((x=hcat(p, z),))
    )
    pure = maximum_a_posteriori(
        StableRNG(1), latent(product_distribution([NoLinkMv(), NoLinkMv()]));
        link=false, initial_params=InitFromParams((x=hcat(z, z),))
    )
    @test informationmatrix(pure) ≈ I
    for fit in (bare, split, known_product), f in (informationmatrix, vcov, stderror, coeftable)
        if proposed
            @test_throws ArgumentError f(fit)
        else
            @test f(fit) !== nothing
        end
    end

    for (parts, initial, dep) in (
        ((tied, NoLinkMv()), hcat(p, z), 1:3),
        ((NoLinkMv(), tied), hcat(z, p), 4:6),
    )
        mixed = maximum_a_posteriori(
            StableRNG(1), latent(product_distribution(parts...));
            link=false, initial_params=InitFromParams((x=initial,))
        )
        @test coef(mixed) ≈ vec(initial)
        cov = vcov(mixed)
        println("Mixed product, covariance of simplex coordinates: ", cov[dep, dep])
        @test sum(cov[dep, dep]) ≈ 1 / 3
    end

    linked = maximum_a_posteriori(StableRNG(1), latent(tied))
    @test_throws ArgumentError informationmatrix(linked)
    for link in (true, false)
        obs = maximum_a_posteriori(StableRNG(1), observed(p); link)
        @test only(informationmatrix(obs)) ≈ 1
    end

    counter = Ref(0)
    fit = maximum_a_posteriori(StableRNG(1), counted(counter))
    counter[] = 0
    @test only(informationmatrix(fit)) ≈ 1
    println("Model evaluations for informationmatrix: ", counter[])
    if proposed
        @test counter[] == parse(Int, read("parent-evaluations.txt", String)) + 1
    else
        write("parent-evaluations.txt", string(counter[]))
    end
end
