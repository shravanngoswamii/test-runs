# Does making the inverse symmetric stop ForwardDiff from throwing in dmnorm, dmt and dwish? Compares main with the candidate fix.
using JuliaBUGS, ADTypes, AbstractMCMC, ChainRules, DifferentiationInterface, Distributions, ForwardDiff, LinearAlgebra, LogDensityProblems, Logging, Random, ReverseDiff
using AdvancedHMC: NUTS
global_logger(NullLogger())
const M = JuliaBUGS.Model
const BP = JuliaBUGS.BUGSPrimitives
println("RESULT julia ", VERSION, " cpu ", Sys.CPU_NAME)

current(m) = (L = JuliaBUGS.Bijectors.cholesky_lower(m); inv_L = inv(L); inv_L' * inv_L)
symmetric(m) = (X = current(m); (X .+ transpose(X)) ./ 2)
use(f) = @eval JuliaBUGS.BUGSPrimitives _inv(m::AbstractMatrix) = $f(m)

outcome(f) = try f() catch e; e isa PosDefException ? :throws : rethrow() end
spd(rng, d) = (A = randn(rng, d, d + 2); A * A' / d)

# 1. The distributions alone, with a dense tangent.
precision(z, d) = (A = reshape(z, d, d); A * A' + I)
targets = (
    dmnorm=(z, d) -> logpdf(BP.dmnorm(zeros(d), precision(z, d)), collect(1.0:d)),
    dmt=(z, d) -> logpdf(BP.dmt(zeros(d), precision(z, d), 5), collect(1.0:d)),
    dwish=(z, d) -> logpdf(BP.dwish(precision(z, d), d + 1), Matrix(2.0I, d, d)),
)
points = Dict(d => [randn(Xoshiro(s), d^2) for s in 1:200] for d in (2, 4))
for (name, f) in pairs(targets), d in (2, 4)
    grads = map((current, symmetric)) do inverse
        use(inverse)
        Base.invokelatest(() -> [outcome(() -> ForwardDiff.gradient(z -> f(z, d), z)) for z in points[d]])
    end
    values = map((current, symmetric)) do inverse
        use(inverse)
        Base.invokelatest(() -> [f(z, d) for z in points[d]])
    end
    fd(z) = [(f(z + 1e-5 * e, d) - f(z - 1e-5 * e, d)) / 2e-5 for e in eachcol(Matrix(1.0I, d^2, d^2))]
    err = Base.invokelatest(() -> maximum(norm(g - fd(z)) / (1 + norm(g)) for (g, z) in zip(grads[2], points[d]) if g !== :throws))
    println("RESULT ", name, " ", d, "x", d, ": throws main ", count(==(:throws), grads[1]), ", fixed ", count(==(:throws), grads[2]), " of 200; values identical ", values[1] == values[2], "; gradient error vs finite differences ", round(err; sigdigits=2))
end

# 2. Whole models.
for name in (:jaws, :birats, :orange_trees_multivariate, :schools)
    ex = getproperty(JuliaBUGS.BUGSExamples, name); Random.seed!(1)
    m = compile(ex.model_def, ex.data, ex.inits)
    x0 = M.getparams(m); xs = [x0 .+ 0.01 .* randn(Xoshiro(s), length(x0)) for s in 1:20]
    res = map((current, symmetric)) do inverse
        use(inverse)
        Base.invokelatest() do
            fd, rd = M.BUGSModelWithGradient(m, AutoForwardDiff()), M.BUGSModelWithGradient(m, AutoReverseDiff(; compile=false))
            [outcome(() -> (last(LogDensityProblems.logdensity_and_gradient(fd, x)), last(LogDensityProblems.logdensity_and_gradient(rd, x)))) for x in xs]
        end
    end
    agree = maximum(norm(a - b) / (1 + norm(b)) for (a, b) in filter(!=(:throws), res[2]); init=0.0)
    println("RESULT ", name, ": throws main ", count(==(:throws), res[1]), ", fixed ", count(==(:throws), res[2]), " of 20; ForwardDiff vs ReverseDiff ", round(agree; sigdigits=2))
end

# 3. Sampling Jaws, started from its initial values.
ex = JuliaBUGS.BUGSExamples.jaws; Random.seed!(1); m = compile(ex.model_def, ex.data, ex.inits)
for (label, inverse) in (("main", current), ("fixed", symmetric)), ad in (AutoForwardDiff(), AutoReverseDiff(; compile=false))
    use(inverse)
    r = map(1:6) do seed
        Base.invokelatest() do
            try AbstractMCMC.sample(Xoshiro(seed), m, NUTS(0.8), 100; adtype=ad, n_adapts=50, progress=false, initial_params=M.getparams(m)); "ok" catch e; first(sprint(showerror, e), 60) end
        end
    end
    println("RESULT jaws NUTS ", label, " ", nameof(typeof(ad)), ": ", r)
end
