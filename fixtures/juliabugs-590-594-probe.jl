using JuliaBUGS
using JuliaBUGS: @bugs, compile, initialize!
using AbstractPPL
using Distributions
using StableRNGs
using SpecialFunctions: gamma, loggamma

const B = JuliaBUGS.BUGSPrimitives
println("JuliaBUGS ", pkgversion(JuliaBUGS), " Distributions ", pkgversion(Distributions))

function show_case(label, f)
    r = try
        v = f()
        "OK $(repr(v))"
    catch e
        "$(nameof(typeof(e))): $(first(sprint(showerror, e), 200))"
    end
    println(rpad(label, 44), " => ", replace(r, '\n' => ' '))
end
logp(m) = AbstractPPL.evaluate!!(m)[2]

println("\n## 594: initialize! with Bool values")
bern = @bugs begin
    z ~ dbern(0.3)
    x ~ dnorm(z, 1)
end
m = compile(bern, (x=0.5,))
draw = rand(StableRNG(3), m)
println("rand(model) = ", draw, " types ", map(typeof, draw))
show_case("initialize!(m, rand(m)) z", () -> initialize!(m, draw).evaluation_env.z)
show_case("initialize!(m, (z=true,)) z", () -> initialize!(m, (z=true,)).evaluation_env.z)
show_case("initialize!(m, (z=1,)) z", () -> initialize!(m, (z=1,)).evaluation_env.z)
show_case("logp after (z=true,)", () -> logp(initialize!(m, (z=true,))))
show_case("logp after (z=1,)", () -> logp(initialize!(m, (z=1,))))
show_case("logp after (z=false,)", () -> logp(initialize!(m, (z=false,))))
show_case("logp after (z=0,)", () -> logp(initialize!(m, (z=0,))))
show_case("compile with (z=true,) z", () -> compile(bern, (x=0.5,), (z=true,)).evaluation_env.z)

arr = @bugs begin
    for i in 1:3
        w[i] ~ dbern(0.5)
    end
    x ~ dnorm(sum(w[]), 1)
end
ma = compile(arr, (x=0.5,))
show_case("w = Vector{Bool}", () -> initialize!(ma, (w=[true, false, true],)).evaluation_env.w)
show_case("w = BitVector", () -> initialize!(ma, (w=BitVector([1, 0, 1]),)).evaluation_env.w)
show_case("w = Vector{Int}", () -> initialize!(ma, (w=[1, 0, 1],)).evaluation_env.w)
show_case("w = [true, missing, false]", () -> length(initialize!(ma, (w=[true, missing, false],)).evaluation_env.w))
show_case("logp w Bool", () -> logp(initialize!(ma, (w=[true, false, true],))))
show_case("logp w Int", () -> logp(initialize!(ma, (w=[1, 0, 1],))))
show_case("logp w BitVector", () -> logp(initialize!(ma, (w=BitVector([1, 0, 1]),))))

cont = @bugs begin
    mu ~ dnorm(0, 1)
    y ~ dnorm(mu, 1)
end
mc = compile(cont, (y=0.5,))
show_case("continuous mu = true", () -> initialize!(mc, (mu=true,)).evaluation_env.mu)
show_case("continuous mu = 1f0 (Float32)", () -> initialize!(mc, (mu=1.0f0,)).evaluation_env.mu)
show_case("continuous mu = Int32(1)", () -> initialize!(mc, (mu=Int32(1),)).evaluation_env.mu)
show_case("compile with mu = 1f0", () -> compile(cont, (y=0.5,), (mu=1.0f0,)).evaluation_env.mu)

println("\n## 590: dhyper default")
show_case("dhyper(5, 4, 3)", () -> B.dhyper(5, 4, 3))
show_case("dhyper(5, 4, 3, 1)", () -> B.dhyper(5, 4, 3, 1))
show_case("dhyper(5, 4, 3, 2)", () -> B.dhyper(5, 4, 3, 2))
hyp = @bugs begin
    x ~ dhyper(5, 4, 3)
end
show_case("@bugs x ~ dhyper(5, 4, 3)", () -> rand(StableRNG(1), compile(hyp, NamedTuple())))
hyp4 = @bugs begin
    x ~ dhyper(5, 4, 3, 1)
end
show_case("@bugs x ~ dhyper(5, 4, 3, 1)", () -> rand(StableRNG(1), compile(hyp4, NamedTuple())))

println("\n## 590: docstring formulas against the code")
lbinom(n, k) = loggamma(n + 1) - loggamma(k + 1) - loggamma(n - k + 1)
for (a, b, n) in ((2, 3, 4), (0.5, 1.7, 6), (3.2, 0.8, 5))
    d = B.dbetabin(a, b, n)
    new = [exp(lbinom(a + x - 1, x) + lbinom(b + n - x - 1, n - x) - lbinom(a + b + n - 1, n)) for x in 0:n]
    old = [exp(lbinom(n, x) + lbinom(a + b - 1, a + x - 1) - lbinom(a + b + n - 1, n)) for x in 0:n]
    p = pdf.(d, 0:n)
    println("dbetabin($a, $b, $n): new max err ", maximum(abs.(new .- p)), "  old max err ", maximum(abs.(old .- p)))
end
for (μ, τ, ν) in ((0.0, 1.0, 3.0), (1.0, 4.0, 5.0), (-2.0, 0.25, 2.5))
    σ = 1 / sqrt(τ)
    d = B.dt(μ, τ, ν)
    xs = (-3.0, 0.0, 0.7, 2.5)
    kern(x) = (1 + ((x - μ) / σ)^2 / ν)^(-(ν + 1) / 2)
    new = [gamma((ν + 1) / 2) / (gamma(ν / 2) * sqrt(ν * π) * σ) * kern(x) for x in xs]
    old = [gamma((ν + 1) / 2) / (gamma(ν / 2) * sqrt(ν * π * σ)) * kern(x) for x in xs]
    p = [pdf(d, x) for x in xs]
    println("dt($μ, $τ, $ν): new max err ", maximum(abs.(new .- p)), "  old max err ", maximum(abs.(old .- p)))
end
for θ in (0.2, 0.7)
    d = B.dgeom(θ)
    new = [(1 - θ)^x * θ for x in 0:5]
    old = [(1 - θ)^(x - 1) * θ for x in 0:5]
    p = pdf.(d, 0:5)
    println("dgeom($θ): minimum ", minimum(d), "  new max err ", maximum(abs.(new .- p)), "  old max err ", maximum(abs.(old .- p)))
end
d = B.dnegbin(0.3, 2)
println("dnegbin(0.3, 2): minimum ", minimum(d), " pdf(0) ", pdf(d, 0))

println("\n## Docstrings")
for f in (B.dt, B.dgeom, B.dbetabin, B.dhyper)
    println("---- ", f)
    println(string(Base.Docs.doc(f)))
end
