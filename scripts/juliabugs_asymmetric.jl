# The two start tests that must not depend on rounding: ForwardDiff throws and the plain density is finite.
using JuliaBUGS, ADTypes, DifferentiationInterface, ForwardDiff, LogDensityProblems, AbstractMCMC, Random
using AdvancedHMC: HMC
const M = JuliaBUGS.Model
using Distributions: MvNormal
JuliaBUGS.@bugs_primitive MvNormal
zero_probability = @bugs begin
    x ~ dnorm(0, 1)
    p[1] = -x
    p[2] = 1 + x
    y ~ dcat(p[1:2])
end
asymmetric = @bugs begin
    x ~ dnorm(0, 1)
    S[1, 1] = 1
    S[1, 2] = x
    S[2, 1] = -x
    S[2, 2] = 1
    y[1:2] ~ MvNormal(mu[1:2], S[1:2, 1:2])
end
for (name, def, data) in (("zero_probability", zero_probability, (; y=2)), ("asymmetric", asymmetric, (; y=[1.0, 2.0], mu=[0.0, 0.0])))
    m = compile(def, data, (; x=0.0)); x = M.getparams(m)
    raw = try LogDensityProblems.logdensity_and_gradient(M.BUGSModelWithGradient(m, AutoForwardDiff()), x) catch e; nameof(typeof(e)) end
    r = try AbstractMCMC.sample(Xoshiro(1), m, HMC(1e-8, 1), 3; adtype=AutoForwardDiff(), n_adapts=0, progress=false); "samples" catch e; first(sprint(showerror, e), 200) end
    println("RESULT ", VERSION, " ", name, ": plain ", LogDensityProblems.logdensity(m, x), ", ForwardDiff ", raw, ", sample: ", r)
end
