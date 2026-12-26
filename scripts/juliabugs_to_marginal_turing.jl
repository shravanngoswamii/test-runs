# JuliaBUGS #540 through Turing itself: does `sample` work on an embedded BUGS model, are the
# posteriors right, and what does the embedding cost?
using Turing, JuliaBUGS
using Turing: NUTS, MH, Gibbs, Prior, sample, @varname
using Mooncake, StableRNGs, Statistics, LinearAlgebra
using ADTypes: AutoForwardDiff, AutoMooncake
using Bijectors, Distributions, LogDensityProblems, LogExpFunctions
using JuliaBUGS: to_marginal, recover_discrete

report(name, value) = println("RESULT ", name, ": ", value)
function attempt(f, name)
    result = try
        f()
    catch e
        string("FAILED ", nameof(typeof(e)), ": ", first(replace(sprint(showerror, e), r"\s+" => " "), 400))
    end
    return report(name, result)
end

for name in (:to_distribution, :to_marginal, Symbol("@model"), :condition)
    owners = [m for m in (Turing, JuliaBUGS) if name in names(m)]
    report("$name exported by", join(nameof.(owners), " and "))
end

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
report("parameter order", JuliaBUGS.Model._marginal_params(d.model))

Turing.@model function embedded(d)
    theta ~ d
    extra ~ Normal(theta[1], 1)
    return theta
end

# The same model written by hand, with `z` summed out.
Turing.@model function by_hand(y)
    mu1 ~ Normal(-2, 1)
    mu2 ~ Normal(2, 1)
    sigma1 ~ Exponential(1)
    sigma2 ~ Exponential(1)
    for v in y
        Turing.@addlogprob! logaddexp(
            log(0.5) + logpdf(Normal(mu1, sigma1), v), log(0.5) + logpdf(Normal(mu2, sigma2), v)
        )
    end
    extra ~ Normal(mu1, 1)
end

reference = sample(StableRNG(1), by_hand(y), NUTS(), 4000; progress=false)
report(
    "by hand",
    [round(mean(reference[v]); digits=2) for v in (@varname(mu1), @varname(mu2), @varname(sigma1), @varname(sigma2), @varname(extra))],
)

for (name, adtype) in (("ForwardDiff", AutoForwardDiff()), ("Mooncake", AutoMooncake()))
    attempt("Turing NUTS, $name") do
        chain = sample(StableRNG(2), embedded(d), NUTS(; adtype), 2000; progress=false)
        global last_chain = chain
        thetas = vec(collect(chain[@varname(theta)]))
        [round.(mean(thetas); digits=2), round(mean(chain[@varname(extra)]); digits=2)]
    end
end
attempt("recover_discrete from a Turing draw") do
    theta = last(vec(collect(last_chain[@varname(theta)])))
    env = recover_discrete(StableRNG(3), d, theta)
    env.z
end
attempt("Turing Gibbs, NUTS on theta and MH on extra") do
    chain = sample(
        StableRNG(4), embedded(d), Gibbs(@varname(theta) => NUTS(200, 0.8), @varname(extra) => MH()), 1000; progress=false
    )
    round.(mean(vec(collect(chain[@varname(theta)]))); digits=2)
end
attempt("Turing Prior") do
    chain = sample(StableRNG(5), embedded(d), Prior(), 500; progress=false)
    round.(mean(vec(collect(chain[@varname(theta)]))); digits=2)
end

# Cost of the embedding, compared with the BUGS model on its own.
Turing.@model just(d) = theta ~ d
for (name, adtype) in (("ForwardDiff", AutoForwardDiff()), ("Mooncake", AutoMooncake()))
    attempt("time per gradient, $name") do
        ldf = Turing.DynamicPPL.LogDensityFunction(
            just(d), Turing.DynamicPPL.getlogjoint_internal, Turing.DynamicPPL.LinkAll(); adtype
        )
        bugs = JuliaBUGS.BUGSModelWithGradient(d.model, adtype)
        u = [0.3, -0.2, 0.1, -0.4]
        best(p) = minimum(@elapsed(LogDensityProblems.logdensity_and_gradient(p, u)) for _ in 1:3000)
        "embedded $(round(1e6 * best(ldf); digits=1)) us, BUGS model alone $(round(1e6 * best(bugs); digits=1)) us"
    end
end

# JuliaBUGS #569: a support that depends on the summed-out latent.
attempt("support depending on the latent, #569") do
    lo, hi = [0.0, 2.0], [1.0, 5.0]
    s = to_marginal(
        """
        model {
          x ~ dcat(p[1:2])
          a ~ dunif(lo[x], hi[x])
          y ~ dnorm(a, 1)
        }
        """; data=(; p=[0.5, 0.5], lo, hi, y=1.5)
    )
    exact(a) = logsumexp([log(0.5) + logpdf(Uniform(lo[k], hi[k]), a) + logpdf(Normal(a, 1), 1.5) for k in 1:2])
    [(; a, to_marginal=logpdf(s, [a]), exact=exact(a)) for a in (0.5, 3.0)]
end
