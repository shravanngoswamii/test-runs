println("# ", only(ARGS))
using Turing, AbstractMCMC, Random
using Turing: DynamicPPL
using AbstractMCMC: SamplingOutput
using StableRNGs: StableRNG
Turing.setprogress!(false)

function probe(f, name)
    line = try
        string(f())
    catch e
        frames = filter(fr -> !fr.from_c, stacktrace(catch_backtrace()))
        "throws $(nameof(typeof(e))) in $(join(unique(string.(getfield.(frames[1:min(6, end)], :func))), " < ")): " *
        first(split(sprint(showerror, e), '\n'))
    end
    println(rpad(name, 44), " | ", line)
end

@model f() = x ~ Normal()

# Draft 2: a sampler's own SamplingOutput bundler that adds 10 to each draw.
struct Counting <: AbstractMCMC.AbstractSampler end
AbstractMCMC.step(::Random.AbstractRNG, ::DynamicPPL.Model, ::Counting; kwargs...) = (1.0, 1.0)
AbstractMCMC.step(::Random.AbstractRNG, ::DynamicPPL.Model, ::Counting, x; kwargs...) = (x + 1, x + 1)
function AbstractMCMC.bundle_samples(
    s::Vector{Float64}, ::DynamicPPL.Model, ::Counting, state, ::Type{SamplingOutput}; kwargs...
)
    return SamplingOutput(reshape(s .+ 10, :, 1))
end
probe("add-10 bundler, chain_type=SamplingOutput") do
    vec(sample(f(), Counting(), 3; chain_type=SamplingOutput).samples)
end
probe("add-10 bundler, chain_type=Any") do
    sample(f(), Counting(), 3; chain_type=Any)
end

# Draft 4: a custom Emcee bundler that takes all walkers together.
struct WalkerChains <: AbstractMCMC.AbstractChains
    size::Tuple{Int,Int}
end
struct WalkerTable
    size::Tuple{Int,Int}
end
for T in (WalkerChains, WalkerTable)
    @eval function AbstractMCMC.bundle_samples(
        samples::Vector{<:Vector}, ::DynamicPPL.Model, ::Emcee, state, ::Type{$T}; kwargs...
    )
        return $T((length(samples), length(first(samples))))
    end
end
probe("grouped Emcee bundler, AbstractChains type") do
    sample(StableRNG(1), f(), Emcee(3), 4; chain_type=WalkerChains)
end
probe("grouped Emcee bundler, plain type") do
    sample(StableRNG(1), f(), Emcee(3), 4; chain_type=WalkerTable)
end

# Draft 1: two Emcee ensembles resumed from the states the output saved.
probe("Emcee(4) x2 resume from sampler_states") do
    out = sample(StableRNG(2), f(), Emcee(4), MCMCSerial(), 5, 2; chain_type=SamplingOutput, save_state=true)
    again = sample(StableRNG(3), f(), Emcee(4), MCMCSerial(), 3, 2; chain_type=SamplingOutput, initial_state=out.sampler_states)
    "saved $(length(out.sampler_states)) states, resumed size $(size(again))"
end

# Draft 3: a sampler with its own collector and bundler.
struct Tallying <: AbstractMCMC.AbstractSampler end
AbstractMCMC.step(::Random.AbstractRNG, ::DynamicPPL.Model, ::Tallying; kwargs...) = (1.0, 1.0)
AbstractMCMC.step(::Random.AbstractRNG, ::DynamicPPL.Model, ::Tallying, x; kwargs...) = (x + 1, x + 1)
mutable struct Tally
    n::Int
    total::Float64
end
AbstractMCMC.samples(sample, ::DynamicPPL.Model, ::Tallying, N::Integer; kwargs...) = Tally(0, 0.0)
function AbstractMCMC.save!!(t::Tally, sample, i::Integer, ::DynamicPPL.Model, ::Tallying, N::Integer; kwargs...)
    t.n += 1
    t.total += sample
    return t
end
AbstractMCMC.bundle_samples(t::Tally, ::DynamicPPL.Model, ::Tallying, state, ::Type{NamedTuple}; kwargs...) =
    (n=t.n, mean=t.total / t.n)
probe("running-summary collector") do
    sample(f(), Tallying(), 3; chain_type=NamedTuple)
end
