using Turing, MCMCChains, Random, Logging
Logging.disable_logging(Logging.Warn)
@model function mixed(y)
    s ~ InverseGamma(2, 3)
    m ~ Normal(0, sqrt(s))
    b ~ MvNormal(zeros(2), I)
    for i in eachindex(y); y[i] ~ Normal(m + b[1], sqrt(s)); end
    return m + 1
end
@model function disc(y)
    k ~ Categorical([0.3, 0.7]); m ~ Normal(0, 1)
    for i in eachindex(y); y[i] ~ Normal(m + k, 1); end
end
y = [1.5, 2.0, 0.3]
M, D = mixed(y), disc(y)
@model gauss(y) = (x ~ MvNormal(zeros(2), I); y ~ Normal(sum(x), 1))
G = gauss(1.0)
check(name, f) = try
    println("PASS  ", rpad(name, 44), f())
catch e
    println("FAIL  ", rpad(name, 44), first(sprint(showerror, e), 300))
end
kw = (progress=false, verbose=false)
spls = ["NUTS" => (M, NUTS(50, 0.8)), "HMC" => (M, HMC(0.05, 5)), "HMCDA" => (M, HMCDA(50, 0.65, 0.3)),
    "MH" => (M, MH()), "ESS" => (G, ESS()), "Prior" => (M, Prior()), "PG" => (D, PG(10)),
    "SMC" => (D, SMC()), "Emcee" => (G, Emcee(10, 2.0)),
    "Gibbs" => (D, Gibbs(:k => PG(10), :m => NUTS(20, 0.8))), "RepeatSampler" => (M, RepeatSampler(MH(), 3))]
for T in (Chains, Chains2), (n, (m, s)) in spls
    check("$n $T", () -> begin
        c = sample(Xoshiro(1), m, s, 60; chain_type=T, kw...)
        @assert c isa T
        ch = Chains(c); show(devnull, MIME("text/plain"), ch)
        miss = [k for k in names(ch, :internals) if any(ismissing, ch[k].data)]
        "$(size(ch)) $(eltype(ch.value.data)) params=$(names(ch, :parameters)) missing in=$miss"
    end)
end
c = sample(Xoshiro(1), M, NUTS(50, 0.8), 60; kw...)
check("default type", () -> typeof(c).name.name)
check("chain[@varname(m)]", () -> size(c[@varname(m)]))
check("chain[@varname(b)]", () -> size(c[@varname(b)]))
check("chain[:m]", () -> size(c[:m]))
for T in (Chains, Chains2)
    d = sample(Xoshiro(1), M, NUTS(50, 0.8), MCMCThreads(), 60, 3; chain_type=T, kw...)
    check("threads, 3 chains $T", () -> (size(Chains(d)), typeof(rhat(d)).name.name))
    check("predict $T", () -> size(Chains(predict(mixed(fill(missing, 3)), d))))
    check("returned $T", () -> size(returned(M, d)))
    check("logjoint $T", () -> size(logjoint(M, d)))
    check("pointwise_loglikelihoods $T", () -> typeof(pointwise_loglikelihoods(M, d)).name.name)
    check("save_state and loadstate $T", () -> begin
        a = sample(Xoshiro(1), M, NUTS(50, 0.8), 60; chain_type=T, save_state=true, kw...)
        size(Chains(sample(Xoshiro(2), M, NUTS(50, 0.8), 20; chain_type=T, initial_state=loadstate(a), kw...)))
    end)
end
