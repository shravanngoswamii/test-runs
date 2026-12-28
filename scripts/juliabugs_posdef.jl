# Where does ForwardDiff throw a PosDefException although the log density is finite? Rounding decides, so it depends on the CPU.
using JuliaBUGS, ADTypes, DifferentiationInterface, ForwardDiff, LinearAlgebra, LogDensityProblems, Logging, Random, AbstractMCMC, ChainRules, ReverseDiff
using AdvancedHMC: NUTS
global_logger(NullLogger())
const M = JuliaBUGS.Model
println("RESULT cpu ", Sys.CPU_NAME, " blas ", BLAS.get_config())
fails(g, x) = try LogDensityProblems.logdensity_and_gradient(g, x); false catch e; e isa PosDefException || rethrow(); true end
inv_ = @bugs begin
    Omega[1:M, 1:M] ~ dwish(R[1:M, 1:M], M)
    Sigma[1:M, 1:M] = inverse(Omega[1:M, 1:M])
    y[1:M] ~ dmnorm(mu[1:M], Sigma[1:M, 1:M])
end
for d in (2, 3, 4)
    m = compile(inv_, (; M=d, R=Matrix(1.0I, d, d), mu=zeros(d), y=collect(1.0:d))); g = M.BUGSModelWithGradient(m, AutoForwardDiff())
    println("RESULT inverse ", d, ": throws ", count(s -> fails(g, M.draw_initial_params(Xoshiro(s), m)), 1:200), " of 200")
end
ex = JuliaBUGS.BUGSExamples.jaws; m = compile(ex.model_def, ex.data, ex.inits); g = M.BUGSModelWithGradient(m, AutoForwardDiff())
println("RESULT jaws: throws ", count(s -> fails(g, M.draw_initial_params(Xoshiro(s), m)), 1:200), " of 200")
for seed in 1:4
    r = try AbstractMCMC.sample(Xoshiro(seed), m, NUTS(0.8), 100; adtype=AutoForwardDiff(), n_adapts=50, progress=false); "100 draws" catch e; first(sprint(showerror, e), 170) end
    println("RESULT jaws ForwardDiff seed ", seed, ": ", r)
end
