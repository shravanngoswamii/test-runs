# The session for the JuliaBUGS issue: each line is evaluated and shown as the REPL shows it.
session = [
    "using JuliaBUGS, Distributions, DifferentiationInterface, ForwardDiff, Mooncake",
    "model = compile(@bugs(\"model { mu ~ dnorm(0, 1)\\n y ~ dnorm(mu, 1) }\"), (; y=1.5));",
    "d = to_distribution(model);",
    "f(x) = logpdf(d, (; mu=x[1]));",
    "gradient(f, AutoForwardDiff(), [0.4])",
    "gradient(f, AutoMooncake(), [0.4])",
    "gradient(f, AutoMooncakeForward(), [0.4])",
]
for line in session
    println("julia> ", line)
    try
        value = Core.eval(Main, Meta.parse(line))
        endswith(line, ";") || value === nothing || (Base.invokelatest(show, IOContext(stdout, :limit => true), MIME("text/plain"), value); println())
    catch e
        print("ERROR: ")
        Base.invokelatest(showerror, IOContext(stdout, :limit => true), e, catch_backtrace())
        println()
    end
    println()
end

# Compiling and differentiating inside one function, where the model's functions are newer
# than the caller.
function scoped()
    model = compile(@bugs("model { mu ~ dnorm(0, 1)\n y ~ dnorm(mu, 1) }"), (; y=1.5))
    inner = to_distribution(model)
    return gradient(x -> logpdf(inner, (; mu=x[1])), AutoMooncake(), [0.4])
end
println("SCOPED ", try
    Base.invokelatest(scoped)
catch e
    first(sprint(showerror, e), 300)
end)
