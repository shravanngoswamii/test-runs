# The issue's reproduction, the test cases, and the cost of the extra symmetrization.
using JuliaBUGS, ADTypes, ChainRules, DifferentiationInterface, Distributions, ForwardDiff, LinearAlgebra, LogDensityProblems, ReverseDiff
using JuliaBUGS: BUGSModelWithGradient
println("RESULT julia ", VERSION)
model_def = @bugs begin
    T[1:2, 1:2] ~ dwish(R[1:2, 1:2], 2)
    y[1:2] ~ dmnorm(mu[1:2], T[1:2, 1:2])
end
data = (; R=[1.0 0.0; 0.0 1.0], mu=[0.0, 0.0], y=[1.0, 2.0])
for T in ([2.0 0.5; 0.5 1.0], [2.0 0.3; 0.3 1.0], [3.0 0.7; 0.7 2.0])
    model = compile(model_def, data, (; T))
    r = try LogDensityProblems.logdensity_and_gradient(BUGSModelWithGradient(model, AutoForwardDiff()), JuliaBUGS.getparams(model)) catch e; sprint(showerror, e) end
    println("RESULT model ", T, ": density ", LogDensityProblems.logdensity(model, JuliaBUGS.getparams(model)), ", ForwardDiff ", r)
end
(; dmnorm, dmt, dwish) = (; JuliaBUGS.dmnorm, JuliaBUGS.dmt, JuliaBUGS.dwish)
A = [1.0 -0.421554 0.15512; -0.421554 1.0 0.447138; 0.15512 0.447138 1.0]
for (name, f) in ("dmnorm" => T -> logpdf(dmnorm(zeros(3), T), [1.0, 2.0, 3.0]), "dmt" => T -> logpdf(dmt(zeros(3), T, 5), [1.0, 2.0, 3.0]), "dwish" => R -> logpdf(dwish(R, 3), A))
    fd = try ForwardDiff.gradient(f, A) catch e; sprint(showerror, e) end
    rd = ReverseDiff.gradient(f, A)
    println("RESULT ", name, " 3x3: ", fd isa String ? fd : "ForwardDiff matches ReverseDiff " * string(fd ≈ rd))
end
best(f) = (f(); minimum(@elapsed(f()) for _ in 1:20000) * 1e6)
for d in (2, 5, 10)
    T = Matrix(2.0I, d, d) .+ 0.1; x = ones(d); mu = zeros(d)
    println("RESULT cost d=", d, ": logpdf(dmnorm) ", round(best(() -> logpdf(dmnorm(mu, T), x)); digits=3), " us")
end
