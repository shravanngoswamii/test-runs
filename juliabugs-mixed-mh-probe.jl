using JuliaBUGS, AbstractPPL, AbstractMCMC, AdvancedMH
using Distributions, OrderedCollections, StableRNGs, Test, LinearAlgebra
using JuliaBUGS: Gibbs
using AbstractPPL: @varname
const head = get(ENV, "REVIEW_REV", "head") == "head"
const tol = 1e-9

@testset "Mixed block and fixed full conditional" begin
    model = compile(@bugs(begin
        k ~ dbern(0.5)
        n ~ dpois(1 + k)
        x ~ dnorm(k, 1)
        z ~ dnorm(x + n, 1)
    end), (;), (; k=0, n=1, x=0.0, z=0.0))
    block = JuliaBUGS.Model.model_parameters(AbstractPPL.condition(model, [@varname(z)]))
    proposals = Dict(@varname(k) => Bernoulli(0.5), @varname(n) => Poisson(1), @varname(x) => Normal())
    mh = StaticMH([proposals[v] for v in block])
    z_mh = RWMH([Normal(0, 0.8)])
    mixed = OrderedDict(block => (mh, 3), [@varname(z)] => z_mh)
    if !head
        @test_throws ArgumentError Gibbs(model, OrderedDict(block => mh, [@varname(z)] => z_mh))
        @test_throws ArgumentError Gibbs(model, mixed)
    else
        gibbs = Gibbs(model, mixed)
        @test_throws ArgumentError Gibbs(model, OrderedDict(
            block => RWMH(MvNormal(zeros(3), I)), [@varname(z)] => z_mh))
        rng, ref_rng = StableRNG(718), StableRNG(718)
        ld = AbstractMCMC.LogDensityModel(model)
        _, state = AbstractMCMC.step(rng, ld, gibbs)
        previous = state.evaluation_env
        seen = Set{Bool}()
        changes = 0
        for _ in 1:40
            # Independent analytic conditional in JuliaBUGS's parameter order.
            function target(q)
                d = Dict(zip(block, q))
                k, n, x = (d[@varname(k)], d[@varname(n)], d[@varname(x)])
                return logpdf(Bernoulli(0.5), k) + logpdf(Poisson(1+k), n) +
                    logpdf(Normal(k, 1), x) + logpdf(Normal(x+n, 1), previous.z)
            end
            start = Float64[getproperty(previous, AbstractPPL.getsym(v)) for v in block]
            analytic_target = AdvancedMH.DensityModel(target)
            _, trans = AbstractMCMC.step(ref_rng, analytic_target, mh; initial_params=start)
            for _ in 1:3
                _, trans = AbstractMCMC.step(ref_rng, analytic_target, mh, trans)
                push!(seen, trans.accepted)
            end
            draw, state = AbstractMCMC.step(rng, ld, gibbs, state)
            got = only(v for (k, v) in state.sub_states if k == block)
            @test got.params == trans.params
            @test got.accepted == trans.accepted
            @test got.lp ≈ trans.lp atol = tol
            @test draw.k isa Int && draw.n isa Int
            z_target = AdvancedMH.DensityModel(q -> logpdf(Normal(draw.x + draw.n, 1), only(q)))
            _, z_state = AbstractMCMC.step(ref_rng, z_target, z_mh; initial_params=[previous.z])
            _, z_state = AbstractMCMC.step(ref_rng, z_target, z_mh, z_state)
            @test draw.z == only(z_state.params)
            changes += draw.z != previous.z
            previous = draw
        end
        @test seen == Set([true, false])
        @test changes > 0
        println("40 matching sweeps, changed z ", changes, " times")
        # Exercise the high-level sampling entry point as well.
        draws = sample(StableRNG(718), model, gibbs, 20; progress=false)
        @test length(draws) == 20
        @test all(d -> d.params[@varname(k)] isa Int && d.params[@varname(n)] isa Int, draws)
    end
end

