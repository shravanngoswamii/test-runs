using JuliaBUGS, AbstractMCMC, AdvancedMH, Distributions, StableRNGs, Test
using JuliaBUGS: Gibbs

model_def = @bugs begin
    n ~ dpois(2)
    y ~ dnorm(n, 1)
end

head = get(ENV, "REVIEW_REV", "head") == "head"
@testset "Gibbs rejected count proposals" begin
    for (n, expected) in ((Int32(0), 0.0), (Int(0), head ? 0 : 0.0),
                         (2^53 + 1, head ? 2^53 : Float64(2^53)))
        model = compile(model_def, (; y=Float64(n)), (; n))
        proposal = DiscreteNonParametric([-1, Int(n)], [0.99, 0.01])
        @test rand(StableRNG(15), proposal) == -1
        sampler = Gibbs(model, StaticMH([proposal]))
        ld = AbstractMCMC.LogDensityModel(model)
        rng = StableRNG(15)
        before, state = AbstractMCMC.step(rng, ld, sampler)
        after, state = AbstractMCMC.step(rng, ld, sampler, state)
        accepted = only(values(state.sub_states)).accepted
        println("rejection ", (repr(before.n), typeof(before.n), repr(after.n),
            typeof(after.n), accepted))
        @test !accepted
        @test before.n === n
        @test after.n === expected
    end
end
