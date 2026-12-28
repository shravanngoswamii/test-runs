# Time per Gibbs sweep with one block per parameter, where `initialize!` runs once per block.
using JuliaBUGS, AbstractMCMC, AdvancedMH, Distributions, Logging, Random
global_logger(NullLogger())

for name in (:rats, :seeds, :epil)
    ex = getproperty(JuliaBUGS.BUGSExamples, name)
    model = compile(ex.model_def, ex.data, ex.inits)
    model = JuliaBUGS.initialize!(model, JuliaBUGS.getparams(model))
    vars = JuliaBUGS.Model.model_parameters(model)
    sampler = JuliaBUGS.Gibbs(JuliaBUGS.OrderedDict([v] => RWMH(MvNormal(zeros(1), 0.01)) for v in vars))
    run(n) = AbstractMCMC.sample(Xoshiro(1), model, sampler, n; progress=false, chain_type=Any)
    run(3)
    n = name === :epil ? 10 : 60
    times = [(@elapsed run(n)) / n * 1e3 for _ in 1:15]
    println("RESULT ", rpad(name, 6), length(vars), " blocks: ", round(minimum(times); digits=3), " ms per sweep, median ", round(sort(times)[8]; digits=3))
end
