# ForwardDiff on the bundled models with a precision matrix, against ReverseDiff.
using JuliaBUGS, ADTypes, AbstractMCMC, ChainRules, DifferentiationInterface, ForwardDiff, LinearAlgebra, LogDensityProblems, Logging, Random, ReverseDiff
using AdvancedHMC: NUTS
global_logger(NullLogger())
const M = JuliaBUGS.Model
outcome(f) = try f() catch e; e isa PosDefException ? :throws : rethrow() end
println("RESULT julia ", VERSION, " cpu ", Sys.CPU_NAME)
for name in (:jaws, :birats, :orange_trees_multivariate, :schools)
    ex = getproperty(JuliaBUGS.BUGSExamples, name); Random.seed!(1)
    m = compile(ex.model_def, ex.data, ex.inits)
    x0 = M.getparams(m)
    xs = [x0 .+ 0.01 .* randn(Xoshiro(s), length(x0)) for s in 1:20]
    fd, rd = M.BUGSModelWithGradient(m, AutoForwardDiff()), M.BUGSModelWithGradient(m, AutoReverseDiff(; compile=false))
    res = [outcome(() -> (last(LogDensityProblems.logdensity_and_gradient(fd, x)), last(LogDensityProblems.logdensity_and_gradient(rd, x)))) for x in xs]
    err = maximum(norm(a - b) / (1 + norm(b)) for (a, b) in filter(!=(:throws), res); init=0.0)
    println("RESULT ", name, ": ForwardDiff throws ", count(==(:throws), res), " of 20, vs ReverseDiff ", round(err; sigdigits=2), ", logdensity ", LogDensityProblems.logdensity(m, x0)); flush(stdout)
end
ex = JuliaBUGS.BUGSExamples.jaws; Random.seed!(1); m = compile(ex.model_def, ex.data, ex.inits)
println("RESULT jaws NUTS ForwardDiff: ", map(1:4) do seed
    try AbstractMCMC.sample(Xoshiro(seed), m, NUTS(0.8), 100; adtype=AutoForwardDiff(), n_adapts=50, progress=false, initial_params=M.getparams(m)); "ok" catch e; first(sprint(showerror, e), 60) end
end)
