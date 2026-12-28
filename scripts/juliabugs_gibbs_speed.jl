# Does keeping the given variables in `initialize!` slow Gibbs down? One block per parameter is the worst case.
using JuliaBUGS, AbstractMCMC, AdvancedMH, Logging, OrderedCollections, Random, Statistics
using JuliaBUGS: RWMH
global_logger(NullLogger())

function setup(name)
    ex = getproperty(JuliaBUGS.BUGSExamples, name)
    model = compile(ex.model_def, ex.data, ex.inits)
    model = JuliaBUGS.initialize!(model, JuliaBUGS.getparams(model))
    return model, JuliaBUGS.Gibbs(model, OrderedDict([v] => RWMH(1) for v in JuliaBUGS.Model.model_parameters(model)))
end
sweeps(model, sampler, n) = AbstractMCMC.sample(Xoshiro(1), model, sampler, n; progress=false, chain_type=Any)

const NEW = :(union(model.given_params, model_parameters(model)))
const OLD = :(model_parameters(model))
use(rhs) = @eval JuliaBUGS.Model function initialize!(model::BUGSModel, initial_params::AbstractVector)
    evaluation_env, _ = AbstractPPL.evaluate!!(model, initial_params)
    given_params = $rhs
    return BangBang.setproperties!!(model, (; evaluation_env, given_params))
end

for (name, n) in ((:seeds, 60), (:rats, 15))
    model, sampler = setup(name)
    times = Dict(:new => Float64[], :old => Float64[])
    for _ in 1:3, (label, rhs) in (:new => NEW, :old => OLD)
        use(rhs)
        Base.invokelatest(sweeps, model, sampler, 2)
        append!(times[label], [(@elapsed Base.invokelatest(sweeps, model, sampler, n)) / n * 1e3 for _ in 1:5])
    end
    println("RESULT ", name, ": ms per sweep, new min ", round(minimum(times[:new]); digits=3), " median ", round(median(times[:new]); digits=3),
        ", old min ", round(minimum(times[:old]); digits=3), " median ", round(median(times[:old]); digits=3))
end
