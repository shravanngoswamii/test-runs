using JuliaBUGS, AbstractPPL, AbstractMCMC, AdvancedMH, AdvancedHMC, ADTypes, Mooncake
using Distributions, OrderedCollections, StableRNGs, LogDensityProblems, Test
using JuliaBUGS: Gibbs, getparams, BUGSModel, BUGSModelWithGradient
using AbstractPPL: @varname

println("versions ", (VERSION, Base.pkgversion(AbstractPPL), Base.pkgversion(AdvancedMH),
    Base.pkgversion(Mooncake), Base.pkgversion(Distributions), Base.pkgversion(AdvancedHMC)))
const head = get(ENV, "REVIEW_REV", "head") == "head"
const tol = 1e-9

@testset "PR 580 public API" begin
@testset "Forced discrete rejection" begin
    model = compile(@bugs(begin n ~ dpois(2) end), (;), (; n=0))
    mh = RWMH([DiscreteNonParametric([-1], [1.0])])
    rng = StableRNG(15)
    model_ld = AbstractMCMC.LogDensityModel(model)
    sampler = Gibbs(model, mh)
    _, state = AbstractMCMC.step(rng, model_ld, sampler)
    for _ in 1:3
        draw, state = AbstractMCMC.step(rng, model_ld, sampler, state)
        t = only(values(state.sub_states))
        println("forced ", (draw.n, typeof(draw.n), t.accepted))
        @test draw.n == 0 && !t.accepted
        @test (draw.n isa Int) == head
    end
end

@testset "Mixed block and fixed full conditional" begin
    model = compile(@bugs(begin
        k ~ dbern(0.5)
        n ~ dpois(1 + k)
        x ~ dnorm(k, 1)
        z ~ dnorm(x + n, 1)
    end), (;), (; k=0, n=1, x=0.0, z=0.0))
    block = AbstractPPL.parameters(AbstractPPL.condition(model, [@varname(z)]))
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
            block => RWMH(MvNormal(zeros(3), ones(3))), [@varname(z)] => z_mh))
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

@testset "Mooncake after a real conditioning update" begin
    model = compile(@bugs(begin
        x ~ dnorm(0, 1)
        n ~ dpois(exp(x))
        y ~ dnorm(n, 1)
    end), (; y=3.0), (; x=0.0, n=1))
    ad = AutoMooncake(; config=nothing)
    sampler = Gibbs(model, OrderedDict(
        @varname(x) => (HMC(0.2, 5), ad), @varname(n) => StaticMH([Poisson(3)]),
    ))
    x_block = [@varname(x)]
    rng = StableRNG(103)
    ld = AbstractMCMC.LogDensityModel(model)
    _, state = AbstractMCMC.step(rng, ld, sampler)
    _, other = AbstractMCMC.step(StableRNG(104), ld, sampler)
    _, other = AbstractMCMC.step(StableRNG(104), ld, sampler, other)
    if head
        @test state.gradient_models !== other.gradient_models
    end
    initial = BUGSModel(state.cached_conditioned_models[x_block]; evaluation_env=state.evaluation_env)
    prep_before = BUGSModelWithGradient(initial, ad).prep
    retained = nothing
    for i in 1:10
        prior_env = state.evaluation_env
        draw, state = AbstractMCMC.step(rng, ld, sampler, state)
        if head && i == 1
            retained = state.gradient_models[x_block].prep
            @test retained !== other.gradient_models[x_block].prep
        end
        if head
            @test state.gradient_models[x_block].prep === retained
        end
        draw.n == prior_env.n && continue
        @test draw.n != initial.evaluation_env.n || prior_env.n != initial.evaluation_env.n
        cond = BUGSModel(state.cached_conditioned_models[x_block]; evaluation_env=draw)
        reused = BUGSModelWithGradient(ad, head ? retained : prep_before, cond)
        fresh = BUGSModelWithGradient(cond, ad)
        for q in ([0.25], [0.75])
            rr = LogDensityProblems.logdensity_and_gradient(reused, q)
            ff = LogDensityProblems.logdensity_and_gradient(fresh, q)
            expected = -only(q) + draw.n - exp(only(q))
            println("conditioning ", (prior_env.n, draw.n, only(q), rr, ff, expected))
            @test only(ff[2]) ≈ expected atol = tol
            if head
                @test rr[1] ≈ ff[1] atol = tol
                @test rr[2] ≈ ff[2] atol = tol
            elseif draw.n != initial.evaluation_env.n
                @test !(rr[2] ≈ ff[2])
            end
        end
    end
end

end
