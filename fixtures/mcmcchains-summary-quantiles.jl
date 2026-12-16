using DelimitedFiles: writedlm

const MODE = only(ARGS)
const PARAMS = [:fare, :travel_time]
const DRAWS = [
    p == 1 ? log(1 + mod(37d + 17c + d * c, 101)) / 5 : sin(d / 11) + 1.2c
    for d in 1:256, p in 1:2, c in 1:4
]
const Q = [0.025, 0.5, 0.975]

if MODE == "flexi"
    using FlexiChains
    chain = FlexiChain{Symbol}(permutedims(DRAWS, (1, 3, 2)), Tuple(Parameter.(PARAMS)))
    show(stdout, MIME"text/plain"(), summarystats(chain))
    println()
    exit()
end

using MCMCChains
chain = Chains(DRAWS, PARAMS)
display(summarystats(chain))
display(quantile(chain; q=Q))
println()

if MODE == "base"
    writedlm("summary-draws.tsv", vcat([DRAWS[:, :, i] for i in axes(DRAWS, 3)]...))
    pooled = summarystats(chain)
    separate = summarystats(chain; append_chains=false)
    individual = summarystats(chain[:, :, 1])
    @assert separate[1].nt.rhat == pooled.nt.rhat
    @assert separate[1].nt.rhat != individual.nt.rhat
    @show separate[1].nt.rhat individual.nt.rhat
else
    summary = summarystats(chain; q=Q)
    display(summary)
    baseline = summarystats(chain)
    @assert isequal(NamedTuple{keys(baseline.nt)}(summary.nt), baseline.nt)
    println()
end

using Random: Xoshiro
example = Chains(randn(Xoshiro(42), 500, 2, 4), [:a, :b])
display(summarystats(example; q=[0.025, 0.5, 0.975]))
println()
