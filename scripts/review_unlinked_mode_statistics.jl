using Turing, StatsBase, StableRNGs, Test, Random
using LinearAlgebra: I
using Logging: Warn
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
@model function unknowns()
    left ~ NoLinkMv()
    right ~ NoLinkMv()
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
    warning = r"entries of x .*linked_vec_length.*distribution or one of its components"
    if proposed
        info = @test_logs (:warn, warning) informationmatrix(pure)
        @test info ≈ I
        fit = maximum_a_posteriori(
            StableRNG(1), unknowns();
            link=false, initial_params=InitFromParams((left=z, right=z))
        )
        @test_logs (:warn, r"entries of (left, right|right, left) .*linked_vec_length") informationmatrix(fit)
    else
        info = @test_logs min_level=Warn informationmatrix(pure)
        @test info ≈ I
    end
    for fit in (bare, split, known_product), f in (informationmatrix, vcov, stderror, coeftable)
        if proposed
            @test_logs min_level=Warn begin
                @test_throws ArgumentError f(fit)
            end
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
        cov = if proposed
            for f in (informationmatrix, stderror, coeftable)
                @test_logs (:warn, warning) f(mixed)
            end
            @test_logs (:warn, warning) vcov(mixed)
        else
            @test_logs min_level=Warn vcov(mixed)
        end
        println("Mixed product, covariance of simplex coordinates: ", cov[dep, dep])
        @test sum(cov[dep, dep]) ≈ 1 / 3
    end

    linked = maximum_a_posteriori(StableRNG(1), latent(tied))
    @test_throws ArgumentError informationmatrix(linked)
    for link in (true, false)
        obs = maximum_a_posteriori(StableRNG(1), observed(p); link)
        info = @test_logs min_level=Warn informationmatrix(obs)
        @test only(info) ≈ 1
    end

    for link in (true, false)
        counter = Ref(0)
        fit = maximum_a_posteriori(StableRNG(1), counted(counter); link)
        counter[] = 0
        info = @test_logs min_level=Warn informationmatrix(fit)
        @test only(info) ≈ 1
        println("Model evaluations for informationmatrix with link=", link, ": ", counter[])
        path = "parent-evaluations-$link.txt"
        if proposed
            @test counter[] == parse(Int, read(path, String)) + Int(!link)
        else
            write(path, string(counter[]))
        end
    end
end
