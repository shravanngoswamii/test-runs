# Inline arrays and keywords in @model: values, gradients and errors in every mode.
using JuliaBUGS, LogDensityProblems, Distributions, Graphs, MetaGraphsNext, Logging, LinearAlgebra, ADTypes, ForwardDiff, ReverseDiff, Mooncake, DifferentiationInterface, LogExpFunctions
using JuliaBUGS: @varname, @model
using JuliaBUGS.BUGSPrimitives: dnorm, dcat, dbern, dmnorm, dgamma
Logging.disable_logging(Logging.Warn)
const LDP = LogDensityProblems
short(e) = first(replace(sprint(showerror, e), "\n" => " / "), 260)
function show_case(f, name)
    r = try
        Base.invokelatest(f)
    catch e
        e isa LoadError && (e = e.error)
        string("ERR ", nameof(typeof(e)), ": ", short(e))
    end
    println("P ", rpad(name, 44), " ", r)
end
r6(x) = round.(x; sigdigits=8)
function modes(m, θ)
    out = String[]
    gen = JuliaBUGS.set_evaluation_mode(m, JuliaBUGS.UseGeneratedLogDensityFunction())
    push!(out, string("graph ", r6(LDP.logdensity(m, θ))))
    push!(out, string("generated ", isnothing(gen.log_density_computation_function) ? "none" : r6(LDP.logdensity(gen, θ))))
    string(JuliaBUGS.model_parameters(m) == JuliaBUGS.model_parameters(gen)) == "true" || push!(out, "ORDER DIFFERS")
    for (n, ad) in ("fd" => AutoForwardDiff(), "rd" => AutoReverseDiff(), "mc" => AutoMooncake(; config=nothing)), (mn, mm) in ("graph" => m, "gen" => gen)
        mn == "gen" && isnothing(gen.log_density_computation_function) && continue
        g = try
            r6(LDP.logdensity_and_gradient(JuliaBUGS.BUGSModelWithGradient(mm, ad), θ)[2])
        catch e
            string(nameof(typeof(e)), " ", first(short(e), 90))
        end
        push!(out, string(n, " ", mn, " ", g))
    end
    join(out, " | ")
end
defs = Pair{String,Any}[
    "scalar name holds a matrix" => (quote
        @model function f((; a, b, y))
            a ~ Normal(); b ~ Normal()
            M = [exp(a) b; b 4 + b^2]
            y[1:2] ~ MvNormal([a, 1], M)
        end
        f((; y=[0.1, 0.2]))
    end, [0.3, -0.2]),
    "matrix passed on to a second node" => (quote
        @model function f((; a, y, z))
            a ~ Normal()
            M = [exp(a) 0; 0 1]
            N = M * [1 0; 0 2]
            y[1:2] ~ MvNormal([0, 0], N)
            z ~ Normal(N[1, 1], 1)
        end
        f((; y=[0.1, 0.2], z=0.3))
    end, [0.3]),
    "matrix assigned to a slice, then indexed" => (quote
        @model function f((; a, y, z))
            a ~ Normal()
            M[1:2, 1:2] = [exp(a) 0; 0 1]
            y[1:2] ~ MvNormal([0, 0], M[1:2, 1:2])
            z ~ Normal(M[1, 1], 1)
        end
        f((; y=[0.1, 0.2], z=0.3))
    end, [0.3]),
    "vcat, transpose and concatenation" => (quote
        @model function f((; a, y))
            a ~ Normal()
            v = [a; 2a]
            w = [v; 3a]
            y ~ Normal(sum(w) + sum([a 2]) + sum([v v]), 1)
        end
        f((; y=0.5))
    end, [0.3]),
    "random walk through a literal" => (quote
        @model function f((; x, y))
            x[1] ~ Normal()
            for i in 2:4
                x[i] ~ Normal(sum([x[i - 1], 0.5]), 1)
            end
            for i in 1:4
                y[i] ~ Normal(x[i]; σ=1) 
            end
        end
        f((; y=[1.0, 2, 3, 4]))
    end, [0.1, 0.2, 0.3, 0.4]),
    "random walk through a keyword" => (quote
        shifted(; loc, scale=1) = Normal(loc, scale)
        @model function f((; x, y))
            x[1] ~ Normal()
            for i in 2:4
                x[i] ~ shifted(; loc=x[i - 1], scale=2)
            end
            for i in 1:4
                y[i] ~ shifted(loc=x[i])
            end
        end
        f((; y=[1.0, 2, 3, 4]))
    end, [0.1, 0.2, 0.3, 0.4]),
    "keyword value is an index expression" => (quote
        @model function f((; b, x, y), g)
            for j in 1:2
                b[j] ~ Normal()
            end
            for i in 1:3
                y[i] ~ truncated(Normal(b[g[i]], 1); lower=b[g[i]] - 1, upper=[5, 6][g[i]])
            end
        end
        f((; y=[1.0, 2, 1]), [1, 2, 1])
    end, [0.1, 1.2]),
    "keyword whose name is a variable" => (quote
        @model function f((; lower, y))
            lower ~ Normal()
            y ~ truncated(Normal(); lower=lower)
        end
        f((; y=1.0))
    end, [0.1]),
    "keyword whose name is another variable" => (quote
        @model function f((; lower, a, y))
            lower ~ Normal()
            a ~ Normal()
            y ~ truncated(Normal(lower, 1); lower=a)
        end
        f((; y=1.0))
    end, [0.1, 0.2]),
    "censored with keywords, observed" => (quote
        @model function f((; a, y))
            a ~ Normal()
            y ~ censored(Normal(a, 1); lower=0, upper=2)
        end
        f((; y=2.0))
    end, [0.3]),
    "BUGS censored imported, keywords" => (quote
        module CensKw
        using JuliaBUGS, Distributions
        using JuliaBUGS: @model
        using JuliaBUGS.BUGSPrimitives: censored
        @model function f((; a, y))
            a ~ Normal()
            y ~ censored(Normal(a, 1); lower=0, upper=2)
        end
        end
        Base.invokelatest(CensKw.f, (; y=2.0))
    end, [0.3]),
    "literal inside an index" => (quote
        @model function f((; x, y))
            for i in 1:3
                x[i] ~ Normal()
            end
            y ~ Normal(sum(x[[1, 3]]), 1)
        end
        f((; y=1.0))
    end, [0.1, 0.2, 0.3]),
    "indexing a literal" => (quote
        @model function f((; a, y), k)
            a ~ Normal()
            y ~ Normal([a, 2a][k], 1)
        end
        f((; y=1.0), 2)
    end, [0.3]),
    "typed literal" => (quote
        @model function f((; a, y))
            a ~ Normal()
            y ~ Normal(sum(Float64[1, 2]) + a, 1)
        end
        f((; y=1.0))
    end, [0.3]),
    "comprehension" => (quote
        @model function f((; a, y))
            a ~ Normal()
            y ~ Normal(sum([a * j for j in 1:2]), 1)
        end
        f((; y=1.0))
    end, [0.3]),
    "broadcast" => (quote
        @model function f((; a, y))
            a ~ Normal()
            y ~ Normal(sum([1, 2] .* a), 1)
        end
        f((; y=1.0))
    end, [0.3]),
    "tuple" => (quote
        @model function f((; a, y))
            a ~ Normal()
            y ~ Normal(sum((a, 1)), 1)
        end
        f((; y=1.0))
    end, [0.3]),
    "adjoint of a literal" => (quote
        @model function f((; a, y))
            a ~ Normal()
            y ~ Normal(sum([a, 1]'), 1)
        end
        f((; y=1.0))
    end, [0.3]),
    "string keyword or symbol value" => (quote
        g(x; mode=:a) = mode === :b ? Normal(x, 2) : Normal(x, 1)
        @model function f((; a, y))
            a ~ Normal()
            y ~ g(a; mode=:b)
        end
        f((; y=1.0))
    end, [0.3]),
    "boolean keyword" => (quote
        g2(x; wide=false) = wide ? Normal(x, 2) : Normal(x, 1)
        @model function f((; a, y))
            a ~ Normal()
            y ~ g2(a; wide=true)
        end
        f((; y=1.0))
    end, [0.3]),
    "empty literal" => (quote
        @model function f((; a, y))
            a ~ Normal()
            y ~ Normal(a + length([]), 1)
        end
        f((; y=1.0))
    end, [0.3]),
    "literal with a missing name" => (quote
        @model function f((; a, y))
            a ~ Normal()
            y ~ Normal(sum([a, nope]), 1)
        end
        f((; y=1.0))
    end, [0.3]),
    "literal of a whole array" => (quote
        @model function f((; x, y))
            for i in 1:3
                x[i] ~ Normal()
            end
            y ~ Normal(sum([x[:]; 1]) + sum([x[1:2] x[2:3]]), 1)
        end
        f((; y=1.0))
    end, [0.1, 0.2, 0.3]),
    "data literal with a float and an int" => (quote
        @model function f((; a, y))
            a ~ Normal()
            c = [1, 2.5]
            k = [2, 1]
            y ~ Normal(a + c[1], 1)
        end
        f((; y=1.0))
    end, [0.3]),
    "data literal used whole" => (quote
        @model function f((; a, y))
            a ~ Normal()
            c = [1, 2.5]
            y ~ Normal(a + sum(c), 1)
        end
        f((; y=1.0))
    end, [0.3]),
    "data slice from a literal" => (quote
        @model function f((; a, y))
            a ~ Normal()
            c[1:2] = [1, 2.5]
            y ~ Normal(a + c[2], 1)
        end
        f((; y=1.0))
    end, [0.3]),
    "helper with a name JuliaBUGS also has" => (quote
        module Clash
        using JuliaBUGS: @model
        using Distributions: Normal
        pow(x, y) = 100x
        phi(x) = 10x
        @model function f((; a, y))
            a ~ Normal()
            y ~ Normal(pow(a, 2) + phi(a), 1)
        end
        end
        Base.invokelatest(Clash.f, (; y=1.0))
    end, [0.3]),
    "helper folded over data" => (quote
        module Clash2
        using JuliaBUGS: @model
        using Distributions: Normal
        pow(x, y) = 100x
        @model function f((; a, y))
            a ~ Normal()
            c = pow(3, 2)
            y ~ Normal(a + c, 1)
        end
        end
        Base.invokelatest(Clash2.f, (; y=1.0))
    end, [0.3]),
]
for (name, (ex, θ)) in defs
    show_case(name) do
        m = Core.eval(Main, name in ("BUGS censored imported, keywords", "helper with a name JuliaBUGS also has", "helper folded over data") ? Expr(:toplevel, filter(x -> !(x isa LineNumberNode), ex.args)...) : ex)
        Base.invokelatest(modes, m, θ)
    end
end
show_case("marginalize a state inside a literal") do
    m = Core.eval(Main, quote
        @model function mix((; z, μ, y))
            μ[1] ~ Normal(-1, 1); μ[2] ~ Normal(1, 1)
            for i in 1:3
                z[i] ~ Categorical([0.4, 0.6])
                y[i] ~ Normal([μ[1], μ[2]][z[i]], 1)
            end
        end
        mix((; y=[-0.5, 0.2, 1.4]))
    end)
    Base.invokelatest() do
        mm = JuliaBUGS.set_evaluation_mode(m, JuliaBUGS.UseAutoMarginalization())
        μ, y = [-0.3, 0.9], [-0.5, 0.2, 1.4]
        want = logpdf(Normal(-1, 1), μ[1]) + logpdf(Normal(1, 1), μ[2]) + sum(logsumexp([log(0.4) + logpdf(Normal(μ[1], 1), v), log(0.6) + logpdf(Normal(μ[2], 1), v)]) for v in y)
        string("got ", LDP.logdensity(mm, μ), " want ", want)
    end
end
show_case("display of the definition") do
    Core.eval(Main, quote
        @model function shown((; a, y), ρ)
            a ~ Normal()
            y[1:2] ~ MvNormal([a, 1], [1 ρ; ρ 1])
        end
    end)
    Base.invokelatest() do
        m = shown((; y=[1.0, 2.0]), 0.2)
        replace(sprint(show, MIME("text/plain"), shown), "\n" => " / ") * " || " * replace(string(m.model_def), "\n" => " / ")
    end
end
println("DONE")
