println("# ", only(ARGS))
using Turing, AbstractMCMC, Random
using Turing: DynamicPPL
using AbstractMCMC: SamplingOutput

struct Doubling <: AbstractMCMC.AbstractSampler end
AbstractMCMC.step(rng::Random.AbstractRNG, ::DynamicPPL.Model, ::Doubling; kwargs...) = (1.0, 1.0)
AbstractMCMC.step(rng::Random.AbstractRNG, ::DynamicPPL.Model, ::Doubling, x; kwargs...) = (x + 1, x + 1)
AbstractMCMC.bundle_samples(
    s::Vector{Float64}, ::DynamicPPL.Model, ::Doubling, state, ::Type{SamplingOutput}; kwargs...
) = SamplingOutput(reshape(2 .* s, :, 1))

@model f() = x ~ Normal()
@show vec(sample(f(), Doubling(), 3; chain_type=SamplingOutput, progress=false).samples)
@show sample(f(), Doubling(), 3; chain_type=Any, progress=false)
