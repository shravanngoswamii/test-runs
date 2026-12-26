# JuliaBUGS #540 inside Turing's `Gibbs`, against the same model written by hand with `z`
# summed out. The same samplers run on both, so a difference is the embedding's.
using Turing, JuliaBUGS
using Turing: NUTS, HMC, MH, Gibbs, sample, @varname
using ADTypes: AutoForwardDiff, AutoMooncake
using Distributions, LogDensityProblems, LogExpFunctions, Mooncake, StableRNGs, Statistics
using JuliaBUGS: to_marginal

source = """
model {
  for (k in 1:2) {
    mu[k] ~ dnorm(m0[k], 1)
    sigma[k] ~ dexp(1)
  }
  for (i in 1:N) {
    z[i] ~ dcat(w[1:2])
    y[i] ~ dnorm(mu[z[i]], 1 / (sigma[z[i]] * sigma[z[i]]))
  }
}
"""
y = [-3.1, -2.8, -3.0, -2.9, -3.2, -3.1, 3.2, 2.9, 3.1, 3.0, 2.8, 3.1]
d = to_marginal(source; data=(; N=length(y), w=[0.5, 0.5], m0=[-2.0, 2.0], y))
println("order ", JuliaBUGS.Model._marginal_params(d.model))

# Both models hold the parameters in the order sigma[2], mu[2], sigma[1], mu[1].
Turing.@model function embedded(d)
    theta ~ d
    extra ~ Normal(theta[4], 1)
end
Turing.@model function by_hand(y)
    theta = Vector{Real}(undef, 4)
    theta[1] ~ Exponential(1)
    theta[2] ~ Normal(2, 1)
    theta[3] ~ Exponential(1)
    theta[4] ~ Normal(-2, 1)
    for v in y
        Turing.@addlogprob! logaddexp(
            log(0.5) + logpdf(Normal(theta[4], theta[3]), v),
            log(0.5) + logpdf(Normal(theta[2], theta[1]), v),
        )
    end
    extra ~ Normal(theta[4], 1)
end

start_embedded = InitFromParams((; theta=[1.0, 2.0, 1.0, -2.0], extra=0.0))
means(chain, ::Val{:embedded}) = mean(vec(collect(chain[@varname(theta)])))
means(chain, ::Val{:by_hand}) = [mean(chain[@varname(theta[i])]) for i in 1:4]
hand_blocks = [@varname(theta[i]) for i in 1:4]

runs = [
    ("NUTS block without nadapts", NUTS(200, 0.8), (;)),
    ("NUTS block with nadapts", NUTS(500, 0.8), (; nadapts=500, discard_initial=500)),
    ("HMC block", HMC(0.03, 10), (; discard_initial=500)),
]
for (name, block, kwargs) in runs
    for (which, model, vns) in
        ((:embedded, embedded(d), @varname(theta)), (:by_hand, by_hand(y), hand_blocks))
        sampler = Gibbs(vns => block, @varname(extra) => MH())
        chain = sample(StableRNG(4), model, sampler, 2000; initial_params=start_embedded, progress=false, kwargs...)
        println(
            "RESULT ", name, ", ", which, ": ", round.(means(chain, Val(which)); digits=2),
            " extra ", round(mean(chain[@varname(extra)]); digits=2),
        )
    end
end

Turing.@model just(d) = theta ~ d
u = [0.3, -0.2, 0.1, -0.4]
gradient(adtype) = LogDensityProblems.logdensity_and_gradient(
    Turing.DynamicPPL.LogDensityFunction(
        just(d), Turing.DynamicPPL.getlogjoint_internal, Turing.DynamicPPL.LinkAll(); adtype
    ),
    u,
)
forward = gradient(AutoForwardDiff())
try
    mooncake = gradient(AutoMooncake())
    println("RESULT Mooncake matches ForwardDiff: ", all(isapprox.(forward, mooncake; rtol=1e-8)))
    chain = sample(StableRNG(2), embedded(d), NUTS(; adtype=AutoMooncake()), 2000; progress=false)
    println("RESULT Turing NUTS with Mooncake: ", round.(means(chain, Val(:embedded)); digits=2))
catch e
    println("RESULT Mooncake FAILED ", nameof(typeof(e)))
end
