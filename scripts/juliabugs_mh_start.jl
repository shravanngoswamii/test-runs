# How often does the generated-mode block in test/advanced_mh.jl get stuck, by starting value?
using JuliaBUGS, AdvancedMH, AbstractMCMC, AbstractPPL, Distributions, OrderedCollections
using Random, StableRNGs
using JuliaBUGS: @model, Gibbs, initialize!
using AdvancedMH: RWMH, StaticMH

JuliaBUGS.@bugs_primitive Normal Poisson

@model function counts_and_means((; x, y), N)
    for i in 1:N
        x[i] ~ Poisson(1)
        y[i] ~ Normal(x[i], 1)
    end
end

const X1, Y3 = @varname(x[1]), @varname(y[3])

function run_chain(model)
    generated = JuliaBUGS.set_evaluation_mode(
        model, JuliaBUGS.UseGeneratedLogDensityFunction()
    )
    env = generated.evaluation_env
    start = (x1=env.x[1], x3=env.x[3], y3=round(env.y[3]; digits=2))
    pair = [X1, Y3]
    others = OrderedDict{Any,Any}(
        v => (AbstractPPL.getsym(v) === :x ? StaticMH([Poisson(1)]) : RWMH([Normal()]))
        for v in setdiff(JuliaBUGS.Model.model_parameters(generated), pair)
    )
    for proposals in ([Poisson(1), Normal()], [Normal(), Poisson(1)])
        sampler_map = merge(OrderedDict{Any,Any}(pair => StaticMH(proposals)), others)
        gibbs = try
            Gibbs(generated, sampler_map)
        catch e
            e isa ArgumentError || rethrow()
            continue
        end
        draws = AbstractMCMC.sample(StableRNG(125), generated, gibbs, 100; progress=false)
        x = [d.params[X1] for d in draws]
        y = [d.params[Y3] for d in draws]
        return (; start, nx=length(unique(x)), ny=length(unique(y)), x, y)
    end
end

const SEEDS = 1:500
stuck(r) = r.nx == 1 || r.ny == 1

random = [(Random.seed!(s); run_chain(counts_and_means((;), 3))) for s in SEEDS]
bad = filter(stuck, random)
println("random start: ", length(bad), " of ", length(SEEDS), " runs fail the test")
foreach(r -> println("  ", r.start, " unique x[1]: ", r.nx, " unique y[3]: ", r.ny), first(bad, 12))

inits = (x=[1, 1, 1], y=[1.0, 1.0, 1.0])
fixed = [
    (Random.seed!(s); run_chain(initialize!(counts_and_means((;), 3), inits))) for s in SEEDS
]
println("fixed start:  ", count(stuck, fixed), " of ", length(SEEDS), " runs fail the test")
println("fixed start gives the same draws every time: ", allequal([(r.x, r.y) for r in fixed]))
println("fixed start: ", fixed[1].start, " unique x[1]: ", fixed[1].nx, " unique y[3]: ", fixed[1].ny)
