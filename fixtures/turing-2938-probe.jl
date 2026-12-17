using AbstractMCMC: AbstractMCMC, SamplingOutput
using DynamicPPL: DynamicPPL
using FlexiChains: FlexiChains
using MCMCChains: MCMCChains
using Random
using StableRNGs: StableRNG
using Turing

const LABEL = only(ARGS)
println("# ", LABEL, " | Julia ", VERSION, " | threads ", Threads.nthreads())
for p in (Turing, DynamicPPL, AbstractMCMC, FlexiChains, MCMCChains)
    println("# ", nameof(p), " ", pkgversion(p))
end
Turing.setprogress!(false)

const VNC = Turing.Inference.DEFAULT_CHAIN_TYPE
const M = @varname(m)

short(e) = first(Base.split(sprint(showerror, e), '\n'))
function probe(f, name)
    line = try
        string(f())
    catch e
        "throws $(nameof(typeof(e))): $(short(e))"
    end
    println(rpad(name, 62), " | ", line)
    return nothing
end
function keep(f, name)
    try
        return f()
    catch e
        println(rpad(name, 62), " | setup throws $(nameof(typeof(e))): $(short(e))")
        return nothing
    end
end

r6(x) = round(x; digits=6)
flat(x) = x isa AbstractArray ? reduce(vcat, map(flat, vec(collect(x))); init=Any[]) : Any[x]
function digest(v)
    v = Float64.(flat(v))
    return "n=$(length(v)) sum=$(r6(sum(v))) low=$(r6.(sort(v)[1:min(3, end)]))"
end
elname(x) = x isa AbstractVector ? "Vector{$(nameof(typeof(first(x))))}" : string(nameof(typeof(x)))

getp(d::DynamicPPL.ParamsWithStats, vn) = d.params[vn]
getp(d::AbstractVector, vn) = map(x -> getp(x, vn), d)
draws(c::FlexiChains.FlexiChain, vn) = collect(vec(c[vn]))
draws(c::MCMCChains.Chains, vn) = collect(vec(c[Symbol(vn)]))
draws(o::SamplingOutput, vn) = map(d -> getp(d, vn), o.samples)
draws(v::AbstractVector, vn) = map(d -> getp(d, vn), v)

labels(c::FlexiChains.FlexiChain) =
    "iters=$(FlexiChains.iter_indices(c)) chains=$(FlexiChains.chain_indices(c))"
labels(c::MCMCChains.Chains) = "range=$(range(c)) size=$(size(c))"
labels(o::SamplingOutput) =
    "iterations=$(o.iterations) size=$(size(o)) eltype=$(elname(o.samples[1]))"
labels(v::AbstractVector) = "raw eltype=$(elname(first(v))) length=$(length(v))"

nstates(c::FlexiChains.FlexiChain) = count(!ismissing, FlexiChains.last_sampler_state(c))
nstates(c::MCMCChains.Chains) = haskey(c.info, :samplerstate) ? "info" : 0
nstates(o::SamplingOutput) = count(!ismissing, o.sampler_states)
nstates(::Any) = "-"

kind(c) = string(nameof(typeof(c)))
describe(c, vn=M) = "$(kind(c)) $(labels(c)) states=$(nstates(c)) $(vn):$(digest(draws(c, vn)))"

stepsizes(v::AbstractVector) = [r6(get(d.stats, :step_size, NaN)) for d in v]

@model function demo(x)
    s ~ InverseGamma(2, 3)
    m ~ Normal(0, sqrt(s))
    for i in eachindex(x)
        x[i] ~ Normal(m, sqrt(s))
    end
    return m + s
end
model = demo([1.5, 2.0])

isdone(rng, model, spl, samples, state, i; kwargs...) = i >= 5

println("\n## fixed-length draws and labels")
samplers = [
    "MH" => MH(),
    "HMC" => HMC(0.2, 3),
    "NUTS" => NUTS(10, 0.8),
    "Gibbs" => Gibbs(:m => HMC(0.2, 3), :s => MH()),
    "PG" => PG(5),
    "Emcee" => Emcee(4),
]
chain_types = ["VNChain" => VNC, "Chains" => MCMCChains.Chains, "SamplingOutput" => SamplingOutput, "Any" => Any]
for (sname, spl) in samplers, (cname, ct) in chain_types
    probe("$sname $cname N=8") do
        describe(sample(StableRNG(1), model, spl, 8; chain_type=ct))
    end
    probe("$sname $cname N=6 discard=3 thin=2 save_state") do
        describe(sample(StableRNG(1), model, spl, 6; chain_type=ct, discard_initial=3, thinning=2, save_state=true))
    end
end

println("\n## convergence sampling")
for (sname, spl) in [samplers; "HMCDA" => HMCDA(5, 0.65, 0.3); "NUTS()" => NUTS()]
    probe("$sname isdone default") do
        describe(sample(StableRNG(2), model, spl, isdone))
    end
    probe("$sname isdone Chains") do
        describe(sample(StableRNG(2), model, spl, isdone; chain_type=MCMCChains.Chains))
    end
    probe("$sname isdone Any") do
        describe(sample(StableRNG(2), model, spl, isdone; chain_type=Any))
    end
end
probe("MH isdone initial_params=InitFromParams") do
    p = DynamicPPL.InitFromParams((m=0.25, s=1.0))
    v = sample(StableRNG(2), model, MH(), isdone; chain_type=Any, initial_params=p)
    "first m=$(r6(getp(first(v), M)))"
end
probe("MH isdone discard=2 thin=3 Chains") do
    describe(sample(StableRNG(2), model, MH(), isdone; chain_type=MCMCChains.Chains, discard_initial=2, thinning=3))
end

println("\n## NUTS adaptation, fresh")
for (name, f) in [
    "N=12 NUTS(5,0.8) keep adapt" => () -> sample(StableRNG(3), model, NUTS(5, 0.8), 12; chain_type=Any, discard_adapt=false),
    "isdone NUTS(5,0.8) keep adapt" => () -> sample(StableRNG(3), model, NUTS(5, 0.8), isdone; chain_type=Any, discard_adapt=false),
    "isdone NUTS(5,0.8)" => () -> sample(StableRNG(3), model, NUTS(5, 0.8), isdone; chain_type=Any),
    "isdone NUTS(0.8) nadapts=3 keep adapt" => () -> sample(StableRNG(3), model, NUTS(0.8), isdone; chain_type=Any, nadapts=3, discard_adapt=false),
    "isdone NUTS(0.8) nadapts=3" => () -> sample(StableRNG(3), model, NUTS(0.8), isdone; chain_type=Any, nadapts=3),
    "isdone NUTS(0, 0.8)" => () -> sample(StableRNG(3), model, NUTS(0, 0.8), isdone; chain_type=Any),
    "isdone HMCDA(5,0.65,0.3) keep adapt" => () -> sample(StableRNG(3), model, HMCDA(5, 0.65, 0.3), isdone; chain_type=Any, discard_adapt=false),
]
    probe(name) do
        v = f()
        "length=$(length(v)) step_size=$(stepsizes(v))"
    end
end
probe("isdone NUTS(5,0.8) VNChain labels") do
    labels(sample(StableRNG(3), model, NUTS(5, 0.8), isdone))
end

println("\n## NUTS adaptation, resumed")
fresh = keep("fresh NUTS(5,0.8) N=10 save_state") do
    sample(StableRNG(4), model, NUTS(5, 0.8), 10; chain_type=MCMCChains.Chains, save_state=true)
end
if fresh !== nothing
    st = loadstate(fresh)
    probe("fresh last step_size") do
        r6(fresh[:step_size][end])
    end
    for (name, f) in [
        "resume N=8 NUTS(5,0.8)" => () -> sample(StableRNG(5), model, NUTS(5, 0.8), 8; chain_type=Any, initial_state=st),
        "resume isdone NUTS(5,0.8)" => () -> sample(StableRNG(5), model, NUTS(5, 0.8), isdone; chain_type=Any, initial_state=st),
        "resume isdone NUTS()" => () -> sample(StableRNG(5), model, NUTS(), isdone; chain_type=Any, initial_state=st),
        "resume isdone NUTS(0.8) nadapts=20" => () -> sample(StableRNG(5), model, NUTS(0.8), isdone; chain_type=Any, initial_state=st, nadapts=20),
        "resume N=8 NUTS(0.8) nadapts=20" => () -> sample(StableRNG(5), model, NUTS(0.8), 8; chain_type=Any, initial_state=st, nadapts=20),
    ]
        probe(name) do
            v = f()
            "length=$(length(v)) step_size=$(stepsizes(v)) m:$(digest(draws(v, M)))"
        end
    end
    probe("resume isdone NUTS(5,0.8) VNChain labels") do
        labels(sample(StableRNG(5), model, NUTS(5, 0.8), isdone; initial_state=st))
    end
    probe("resume N=8 NUTS(5,0.8) Chains labels") do
        labels(sample(StableRNG(5), model, NUTS(5, 0.8), 8; initial_state=st, chain_type=MCMCChains.Chains))
    end
end

println("\n## resume other samplers")
for (sname, spl) in ["MH" => MH(), "Gibbs" => Gibbs(:m => HMC(0.2, 3), :s => MH()), "PG" => PG(5)]
    probe("$sname resume VNChain") do
        c = sample(StableRNG(6), model, spl, 6; save_state=true)
        describe(sample(StableRNG(7), model, spl, 4; initial_state=only(loadstate(c))))
    end
    probe("$sname resume Chains") do
        c = sample(StableRNG(6), model, spl, 6; save_state=true, chain_type=MCMCChains.Chains)
        describe(sample(StableRNG(7), model, spl, 4; initial_state=loadstate(c), chain_type=MCMCChains.Chains))
    end
end

println("\n## Emcee ensembles")
for ens in (MCMCSerial(), MCMCThreads()), (cname, ct) in chain_types
    probe("Emcee $(nameof(typeof(ens))) x2 $cname") do
        describe(sample(StableRNG(8), model, Emcee(4), ens, 5, 2; chain_type=ct, save_state=true))
    end
end
probe("Emcee single resume VNChain loadstate[1]") do
    c = sample(StableRNG(8), model, Emcee(4), 5; save_state=true)
    describe(sample(StableRNG(9), model, Emcee(4), 3; initial_state=loadstate(c)[1]))
end
probe("Emcee single resume Chains") do
    c = sample(StableRNG(8), model, Emcee(4), 5; save_state=true, chain_type=MCMCChains.Chains)
    describe(sample(StableRNG(9), model, Emcee(4), 3; initial_state=loadstate(c), chain_type=MCMCChains.Chains))
end
probe("Emcee single resume SamplingOutput sampler_states[1]") do
    o = sample(StableRNG(8), model, Emcee(4), 5; save_state=true, chain_type=SamplingOutput)
    describe(sample(StableRNG(9), model, Emcee(4), 3; initial_state=o.sampler_states[1], chain_type=SamplingOutput))
end
for (cname, ct, getstate) in [
    ("VNChain", VNC, loadstate),
    ("Chains", MCMCChains.Chains, loadstate),
    ("SamplingOutput", SamplingOutput, o -> o.sampler_states),
]
    probe("Emcee x2 resume $cname all saved states") do
        c = sample(StableRNG(8), model, Emcee(4), MCMCSerial(), 5, 2; save_state=true, chain_type=ct)
        s = getstate(c)
        "$(s isa AbstractVector ? length(s) : typeof(s)) states -> " *
        describe(sample(StableRNG(9), model, Emcee(4), MCMCSerial(), 3, 2; initial_state=s, chain_type=ct))
    end
    probe("Emcee x2 resume $cname states[[1,end]]") do
        c = sample(StableRNG(8), model, Emcee(4), MCMCSerial(), 5, 2; save_state=true, chain_type=ct)
        s = getstate(c)
        describe(sample(StableRNG(9), model, Emcee(4), MCMCSerial(), 3, 2; initial_state=s[[1, end]], chain_type=ct))
    end
end

println("\n## custom bundlers")
const CALLS = String[]
struct RecordedChains <: AbstractMCMC.AbstractChains
    calls::Vector{String}
end
struct RecordedPlain
    calls::Vector{String}
end
const Recorded = Union{RecordedChains,RecordedPlain}
function record(tag, samples, state, kwargs)
    ks = sort!(collect(keys(kwargs)))
    vals = [k => get(kwargs, k, nothing) for k in (:discard_initial, :thinning, :save_state, :nadapts, :marker)]
    push!(
        CALLS,
        "$tag samples=$(elname(first(samples)))x$(length(samples)) state=$(nameof(typeof(state))) " *
        "stats=$(nameof(typeof(get(kwargs, :stats, nothing)))) kw=$(ks) $(vals)",
    )
    return nothing
end
function AbstractMCMC.bundle_samples(
    samples::AbstractVector, ::DynamicPPL.Model, ::AbstractMCMC.AbstractSampler, state, ::Type{T}; kwargs...
) where {T<:Recorded}
    record("generic", samples, state, kwargs)
    return T(copy(CALLS))
end
function AbstractMCMC.bundle_samples(
    samples::Vector{<:Vector}, ::DynamicPPL.Model, ::Emcee, state::Turing.Inference.EmceeState, ::Type{T}; kwargs...
) where {T<:Recorded}
    record("grouped-walkers", samples, state, kwargs)
    return T(copy(CALLS))
end
AbstractMCMC.chainscat(c::RecordedChains, cs::RecordedChains...) =
    RecordedChains(["chainscat of $(1 + length(cs))"; copy(CALLS)])
AbstractMCMC.chainsstack(cs::AbstractVector{RecordedChains}) =
    RecordedChains(["chainsstack of $(length(cs))"; copy(CALLS)])
showcalls(r) = join(r.calls, " || ")
showcalls(r::AbstractVector) = "vector of $(length(r)): " * join(map(showcalls, r), " ## ")

for (tname, T) in ["RecordedChains" => RecordedChains, "RecordedPlain" => RecordedPlain]
    for (name, f) in [
        "MH N=4 discard=2 thin=2 marker" => () -> sample(StableRNG(10), model, MH(), 4; chain_type=T, discard_initial=2, thinning=2, marker=1),
        "NUTS(3,0.8) N=4" => () -> sample(StableRNG(10), model, NUTS(3, 0.8), 4; chain_type=T),
        "NUTS(3,0.8) N=4 save_state" => () -> sample(StableRNG(10), model, NUTS(3, 0.8), 4; chain_type=T, save_state=true),
        "MH isdone" => () -> sample(StableRNG(10), model, MH(), isdone; chain_type=T),
        "Emcee(3) N=4" => () -> sample(StableRNG(10), model, Emcee(3), 4; chain_type=T),
        "Emcee(3) MCMCSerial x2 N=4" => () -> sample(StableRNG(10), model, Emcee(3), MCMCSerial(), 4, 2; chain_type=T),
    ]
        probe("$tname $name") do
            empty!(CALLS)
            showcalls(f())
        end
    end
end

println("\n## callback arguments")
probe("MH N=3 discard=2 callback") do
    log = String[]
    cb(rng, model, spl, sample, state, i; kwargs...) =
        push!(log, "$i:$(nameof(typeof(sample))):$(nameof(typeof(state))):$(sort!(collect(keys(kwargs))))")
    sample(StableRNG(11), model, MH(), 3; callback=cb, discard_initial=2, marker=1)
    join(log, " ")
end
probe("NUTS(3,0.8) isdone callback count") do
    n = Ref(0)
    cb(args...; kwargs...) = (n[] += 1)
    c = sample(StableRNG(11), model, NUTS(3, 0.8), isdone; callback=cb)
    "callbacks=$(n[]) $(labels(c))"
end

println("\n## toy samplers with their own SamplingOutput bundler or collector")
struct Doubling <: AbstractMCMC.AbstractSampler end
struct Tallying <: AbstractMCMC.AbstractSampler end
const Toy = Union{Doubling,Tallying}
AbstractMCMC.step(rng::AbstractRNG, ::DynamicPPL.Model, ::Toy; kwargs...) = (x = 1.0 + rand(rng); (x, x))
AbstractMCMC.step(rng::AbstractRNG, ::DynamicPPL.Model, ::Toy, x; kwargs...) = (y = x + 1.0; (y, y))

const SO_CALLS = Ref(0)
function AbstractMCMC.bundle_samples(
    samples::Vector{Float64}, ::DynamicPPL.Model, ::Doubling, state, ::Type{SamplingOutput};
    discard_initial=0, thinning=1, kwargs...,
)
    SO_CALLS[] += 1
    return SamplingOutput(
        reshape(2 .* samples, :, 1);
        iterations=range(discard_initial + 1; step=thinning, length=length(samples)),
    )
end
for (cname, ct) in ["SamplingOutput" => SamplingOutput, "Any" => Any]
    probe("Doubling N=3 $cname") do
        SO_CALLS[] = 0
        out = sample(StableRNG(12), model, Doubling(), 3; chain_type=ct)
        vals = out isa SamplingOutput ? vec(out.samples) : out
        "result=$(kind(out)) values=$(vals) SamplingOutput bundler calls=$(SO_CALLS[])"
    end
end

struct Tally
    xs::Vector{Float64}
end
struct TallyChain
    n::Int
    total::Float64
end
AbstractMCMC.samples(sample, ::DynamicPPL.Model, ::Tallying, N::Integer; kwargs...) = Tally(Float64[])
AbstractMCMC.samples(sample, ::DynamicPPL.Model, ::Tallying; kwargs...) = Tally(Float64[])
AbstractMCMC.save!!(t::Tally, sample, i::Integer, ::DynamicPPL.Model, ::Tallying, N::Integer; kwargs...) = (push!(t.xs, sample); t)
AbstractMCMC.save!!(t::Tally, sample, i::Integer, ::DynamicPPL.Model, ::Tallying; kwargs...) = (push!(t.xs, sample); t)
AbstractMCMC.bundle_samples(t::Tally, ::DynamicPPL.Model, ::Tallying, state, ::Type{TallyChain}; kwargs...) =
    TallyChain(length(t.xs), sum(t.xs))
probe("Tallying N=3 TallyChain") do
    sample(StableRNG(12), model, Tallying(), 3; chain_type=TallyChain)
end
probe("Tallying isdone TallyChain") do
    sample(StableRNG(12), model, Tallying(), isdone; chain_type=TallyChain)
end

println("\n## sampling to prediction")
@model function line(x, y)
    a ~ Normal(0, 2)
    b ~ Normal(0, 2)
    σ ~ Exponential(1)
    for i in eachindex(x)
        y[i] ~ Normal(a + b * x[i], σ)
    end
end
fit = line([-1.0, 0.0, 1.0, 2.0], [-1.1, 0.2, 0.9, 2.1])
future = line([3.0, 4.0], fill(missing, 2))
for (cname, ct) in ["VNChain" => VNC, "Chains" => MCMCChains.Chains]
    probe("NUTS x2 -> predict $cname") do
        c = sample(StableRNG(13), fit, NUTS(50, 0.8), MCMCSerial(), 100, 2; chain_type=ct)
        p = predict(StableRNG(14), future, c)
        "fit $(describe(c, @varname(b))) || predict $(describe(p, @varname(y[2])))"
    end
    probe("NUTS isdone -> predict $cname") do
        c = sample(StableRNG(13), fit, NUTS(50, 0.8), (args...; kw...) -> args[end] >= 40; chain_type=ct)
        p = predict(StableRNG(14), future, c)
        "fit $(describe(c, @varname(b))) || predict $(describe(p, @varname(y[2])))"
    end
end
println("\n# done")
