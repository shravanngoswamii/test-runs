# dmnorm, dmt and dwish under every backend: does it run, is it right, and what does it cost?
using JuliaBUGS, ADTypes, ChainRules, DifferentiationInterface, Distributions, ForwardDiff, LinearAlgebra, Random, ReverseDiff
const BACKENDS = Any["ForwardDiff" => AutoForwardDiff(), "ReverseDiff" => AutoReverseDiff(; compile=false), "ReverseDiff compiled" => AutoReverseDiff(; compile=true)]
if get(ENV, "WITH_MOONCAKE", "true") == "true"
    @eval using Mooncake
    push!(BACKENDS, "Mooncake" => AutoMooncake(; config=nothing))
end
println("RESULT julia ", VERSION)
spd(d) = (A = randn(Xoshiro(d), d, d + 2); Matrix(Symmetric(A * A' / d + I)))
targets(d) = (
    dmnorm=v -> logpdf(JuliaBUGS.dmnorm(zeros(d), reshape(v, d, d)), collect(1.0:d)),
    dmt=v -> logpdf(JuliaBUGS.dmt(zeros(d), reshape(v, d, d), 5), collect(1.0:d)),
    dwish=v -> logpdf(JuliaBUGS.dwish(reshape(v, d, d), d + 1), spd(d)),
)
best(f, n) = minimum(@elapsed(f()) for _ in 1:n) * 1e6
for d in (3, 8), (name, f) in pairs(targets(d))
    v = vec(spd(d)); h = 1e-6
    difference = [(f(v + h * e) - f(v - h * e)) / 2h for e in eachcol(Matrix(1.0I, d^2, d^2))]
    f(v)
    line = "RESULT $name $(d)x$d: value $(f(v)) in $(round(best(() -> f(v), 5000); digits=2)) us"
    for (label, ad) in BACKENDS
        line *= " | " * label * " " * try
            prep = prepare_gradient(f, ad, v); g = gradient(f, prep, ad, v)
            string(isapprox(g, difference; rtol=1e-6) ? "right" : "WRONG", " ", round(best(() -> gradient(f, prep, ad, v), 500); digits=1), " us")
        catch e
            string("throws ", nameof(typeof(e)))
        end
    end
    println(line); flush(stdout)
end
