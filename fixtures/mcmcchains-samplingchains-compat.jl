using AbstractMCMC
using MCMCChains
using Random
using Serialization
using Test

const mode, label = ARGS[1], ARGS[2]
const file = length(ARGS) > 2 ? ARGS[3] : ""
println(
    "Julia ", VERSION, " | ", label, " | ", mode,
    " | AbstractMCMC ", pkgversion(AbstractMCMC),
    " | MCMCChains ", pkgversion(MCMCChains),
    " | SamplingChains defined: ", isdefined(MCMCChains, :SamplingChains),
)

function fixed_chain()
    values = randn(Xoshiro(7), 400, 3, 4)
    values[:, 2, :] .= cumsum(values[:, 2, :]; dims = 1) ./ 10
    chain = Chains(values, [:a, :b, :lp], Dict(:internals => [:lp]); start = 101, thin = 2)
    return setinfo(chain, (note = "legacy", samplerstate = fill(nothing, 4)))
end

function summary_numbers(chain)
    stats = summarystats(chain)
    return (
        mean = stats[:, :mean],
        ess = stats[:, :ess_bulk],
        rhat = stats[:, :rhat],
        gelman = gelmandiag(chain)[:, :psrf],
        q = quantile(chain)[:, Symbol("50.0%")],
    )
end

if mode == "write"
    chain = fixed_chain()
    serialize(file, (chain = chain, numbers = summary_numbers(chain)))
    println("wrote ", file)
elseif mode == "read"
    @testset "serialized Chains from base at $(label)" begin
        saved = deserialize(file)
        chain = saved.chain
        fresh = fixed_chain()
        @test chain isa Chains
        @test Array(chain) == Array(fresh)
        @test names(chain) == names(fresh)
        @test range(chain) == range(fresh) == 101:2:899
        @test chain.info.note == "legacy"
        @test names(chain, :internals) == [:lp]
        @test isequal(summary_numbers(chain), saved.numbers)
        @test isequal(summary_numbers(chain), summary_numbers(fresh))
    end
else
    @testset "ordinary Chains workflow at $(label)" begin
        @test isdefined(MCMCChains, :SamplingChains) == (pkgversion(AbstractMCMC) >= v"5.18.0")
        chain = fixed_chain()
        numbers = summary_numbers(chain)
        @test all(isfinite, numbers.ess)
        @test numbers.rhat[2] > numbers.rhat[1]
        @test size(chain[:, [:a], :]) == (400, 1, 4)
        @test size(chainscat(chain[:, :, 1:2], chain[:, :, 3:4])) == (400, 3, 4)
        @test size(AbstractMCMC.chainsstack([chain[:, :, [1]], chain[:, :, [2]]])) == (400, 3, 2)
        @test size(Array(Chains(chain, :parameters))) == (1600, 2)
        @test size(sample(Xoshiro(1), chain, 25)) == (25, 3, 1)
        show(devnull, MIME"text/plain"(), chain)
        describe(devnull, chain)
        println("ess_bulk ", round.(numbers.ess; digits = 1), " rhat ", round.(numbers.rhat; digits = 4))
    end
end
