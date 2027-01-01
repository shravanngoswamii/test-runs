using Pkg
using Turing, Random, StableRNGs

for name in ("Turing", "DynamicPPL", "Bijectors", "ForwardDiff", "DiffRules")
    for (_, info) in Pkg.dependencies()
        info.name == name && println(name, " ", info.version, info.is_tracking_path ? " (local copy)" : "")
    end
end
Turing.setprogress!(false)

# The model on the coin flipping tutorial page.
@model function coinflip(; N::Int)
    p ~ Beta(1, 1)
    y ~ filldist(Bernoulli(p), N)
    return y
end

# The model from the DiffRules report.
@model function globe_toss(W, N)
    p ~ Uniform(0, 1)
    return W ~ Binomial(N, p)
end

data = Float64.(rand(StableRNG(12), Bernoulli(0.5), 100))
models = (
    "coinflip (Beta prior, Bernoulli)" => (coinflip(; N=length(data)) | (; y=data)),
    "globe_toss (Uniform prior, Binomial)" => globe_toss(6, 9),
)

nseeds = parse(Int, get(ENV, "NSEEDS", "100"))
for (name, model) in models
    failed = Int[]
    means = Float64[]
    for seed in 1:nseeds
        try
            chain = sample(StableRNG(seed), model, NUTS(), 500)
            push!(means, mean(chain[:p]))
        catch err
            err isa DomainError || rethrow()
            push!(failed, seed)
        end
    end
    println(name, ": ", nseeds - length(failed), " of ", nseeds, " seeds sampled, ", length(failed), " threw DomainError")
    isempty(failed) || println("  first failing seeds: ", first(failed, 8))
    isempty(means) || println("  posterior mean of p over the seeds that ran: ", round(sum(means) / length(means); digits=4))
end
