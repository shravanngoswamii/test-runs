# Mooncake gradients of a BUGS model's log density taken from outside `BUGSModelWithGradient`,
# with nothing but JuliaBUGS and public functions. Run on several JuliaBUGS versions.
using JuliaBUGS, ADTypes, Distributions, LogDensityProblems, LogDensityProblemsAD
using DifferentiationInterface, ForwardDiff, Mooncake
import DifferentiationInterface as DI

model_def = @bugs begin
    mu ~ dnorm(0, 1)
    z ~ dbern(0.3)
    y ~ dnorm(mu + z, 1)
end
continuous_def = @bugs begin
    mu ~ dnorm(0, 1)
    y ~ dnorm(mu, 1)
end
continuous = compile(continuous_def, (; y=1.5))
mixture = compile(model_def, (; y=1.5))
modes = (
    graph=continuous,
    generated=JuliaBUGS.set_evaluation_mode(continuous, JuliaBUGS.UseGeneratedLogDensityFunction()),
    marginalized=JuliaBUGS.set_evaluation_mode(mixture, JuliaBUGS.UseAutoMarginalization()),
)
adtype = AutoMooncake(; config=nothing)
x = [0.4]

function attempt(f, name, expected)
    result = try
        gradient = f()
        isapprox(gradient, expected; rtol=1e-8) ? "right" : "WRONG $gradient, expected $expected"
    catch e
        string("FAILS ", nameof(typeof(e)), ": ", first(replace(sprint(showerror, e), r"\s+" => " "), 160))
    end
    println("RESULT ", rpad(name, 48), result)
end

for (mode, model) in pairs(modes)
    # Finite differences, so that no AD backend decides what is right.
    f = v -> LogDensityProblems.logdensity(model, v)
    expected = [(f(x .+ 1e-5) - f(x .- 1e-5)) / 2e-5]
    close(g) = isapprox(g, expected; rtol=1e-6) ? expected : g
    attempt("$mode, BUGSModelWithGradient", expected) do
        wrapped = JuliaBUGS.BUGSModelWithGradient(model, adtype)
        close(last(LogDensityProblems.logdensity_and_gradient(wrapped, x)))
    end
    attempt("$mode, ADgradient", expected) do
        wrapped = ADgradient(adtype, model)
        close(last(LogDensityProblems.logdensity_and_gradient(wrapped, x)))
    end
    attempt("$mode, logdensity inside a function", expected) do
        close(DI.gradient(f, adtype, x))
    end
    attempt("$mode, same with ForwardDiff", expected) do
        close(DI.gradient(f, AutoForwardDiff(), x))
    end
end

d = to_distribution(continuous)
g = v -> logpdf(d, (; mu=v[1]))
expected = ForwardDiff.gradient(g, x)
attempt("logpdf of to_distribution", expected) do
    DI.gradient(g, adtype, x)
end
