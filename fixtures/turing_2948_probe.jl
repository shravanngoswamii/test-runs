# Base-vs-head probe for TuringLang/Turing.jl#2948. Prints one `KEY => value` line per check.
using Turing, MCMCChains, Random, AbstractMCMC, DynamicPPL, LinearAlgebra
using InferenceObjects: InferenceData

const HEAD = get(ENV, "REVIEW_HEAD", "false") == "true"
println("REF => ", HEAD ? "head" : "base", "  threads=", Threads.nthreads())

function report(tag, f)
    try
        println(tag, " => ", f())
    catch e
        msg = sprint(showerror, e)
        println(tag, " => ERROR ", first(replace(msg, '\n' => ' '), 400))
    end
end

@model function m(y)
    s ~ InverseGamma(2, 3)
    μ ~ Normal(0, sqrt(s))
    x ~ MvNormal(zeros(2), I)
    for i in eachindex(y)
        y[i] ~ Normal(μ + x[1], sqrt(s))
    end
    return (; total=μ + x[1])
end
const model = m([1.5, 2.0])

valhash(c::MCMCChains.Chains) = hash(round.(Float64.(replace(c.value.data, missing => NaN)); digits=10))

function chaininfo(c::MCMCChains.Chains)
    return (
        size=size(c),
        range=range(c),
        sections=Dict(k => string.(v) for (k, v) in pairs(c.name_map)),
        info_keys=sort(collect(string.(keys(c.info)))),
        logevidence=c.logevidence,
        valhash=valhash(c),
    )
end
chaininfo(c) = (type=typeof(c),)

const SAMPLERS = [
    "NUTS" => NUTS(),
    "HMC" => HMC(0.1, 5),
    "MH" => MH(),
    "Gibbs" => Gibbs(@varname(s) => MH(), (@varname(μ), @varname(x)) => HMC(0.1, 5)),
    "PG" => PG(10),
    "Prior" => Prior(),
    "Emcee" => Emcee(4),
]

for (name, spl) in SAMPLERS
    report("chains1/$name", () -> chaininfo(sample(Xoshiro(1), model, spl, 20; chain_type=Chains, progress=false, verbose=false)))
    report("chains2/$name", () -> chaininfo(sample(Xoshiro(1), model, spl, MCMCThreads(), 20, 2; chain_type=Chains, progress=false, verbose=false)))
end
report("chains1/SMC", () -> chaininfo(sample(Xoshiro(1), model, SMC(), 20; chain_type=Chains, progress=false, verbose=false)))

report("thin/NUTS", () -> chaininfo(sample(Xoshiro(1), model, NUTS(), 10; discard_initial=3, thinning=2, chain_type=Chains, progress=false, verbose=false)))
report("thin2/NUTS", () -> chaininfo(sample(Xoshiro(1), model, NUTS(), MCMCSerial(), 10, 2; discard_initial=3, thinning=2, chain_type=Chains, progress=false, verbose=false)))

# Chain2 and InferenceData.
report("chains2type/NUTS", () -> begin
    c = sample(Xoshiro(1), model, NUTS(), MCMCSerial(), 10, 2; chain_type=MCMCChains.Chains2, progress=false, verbose=false)
    (typeof(c).name.name, size(c), c.iterations, summarystats(c) isa Any)
end)
report("idata/NUTS", () -> begin
    c = sample(Xoshiro(1), model, NUTS(), MCMCSerial(), 10, 2; chain_type=InferenceData, progress=false, verbose=false)
    (groups=propertynames(c), post=keys(c.posterior), stats=keys(c.sample_stats), sizex=size(c.posterior.x))
end)

# Default output.
report("default/type", () -> typeof(sample(Xoshiro(1), model, NUTS(), 5; progress=false, verbose=false)).name.name)
report("any/1", () -> begin
    c = sample(Xoshiro(1), model, MH(), 5; chain_type=Any, progress=false, verbose=false)
    (typeof(c).name.name, c isa AbstractArray ? size(c) : size(c.samples))
end)
report("vectorany/1", () -> begin
    c = sample(Xoshiro(1), model, MH(), 5; chain_type=Vector{Any}, progress=false, verbose=false)
    (typeof(c), length(c))
end)

# Callbacks see every iteration with every chain type.
for ct in (Chains, AbstractMCMC.SamplingOutput)
    report("callback/$(nameof(ct))", () -> begin
        is = Int[]
        sample(Xoshiro(1), model, MH(), 7; chain_type=ct, callback=(args...; kw...) -> push!(is, args[6]), progress=false, verbose=false)
        is
    end)
end

# Convergence sampling.
report("isdone/Chains", () -> begin
    isdone(rng, model, spl, samples, state, i; kwargs...) = i >= 6
    size(sample(Xoshiro(1), model, MH(), isdone; chain_type=Chains, progress=false, verbose=false))
end)

# Resume. `loadstate` shape, and the resumed run continues from the saved state.
for ct in (Chains, AbstractMCMC.SamplingOutput)
    tag = nameof(ct)
    report("resume1/$tag", () -> begin
        c = sample(Xoshiro(1), model, NUTS(), 10; chain_type=ct, save_state=true, progress=false, verbose=false)
        st = loadstate(c)
        st1 = st isa AbstractVector ? only(st) : st
        r = sample(Xoshiro(2), model, NUTS(), 5; chain_type=ct, initial_state=st1, progress=false, verbose=false)
        (typeof(st).name.name, st1.i, size(r))
    end)
    report("resume2/$tag", () -> begin
        c = sample(Xoshiro(1), model, NUTS(), MCMCThreads(), 10, 2; chain_type=ct, save_state=true, progress=false, verbose=false)
        st = loadstate(c)
        r = sample(Xoshiro(2), model, NUTS(), MCMCThreads(), 5, 2; chain_type=ct, initial_state=st, progress=false, verbose=false)
        (length(st), [s.i for s in st], size(r))
    end)
    report("resume1via-ensemble/$tag", () -> begin
        c = sample(Xoshiro(1), model, MH(), MCMCSerial(), 10, 1; chain_type=ct, save_state=true, progress=false, verbose=false)
        st = loadstate(c)
        r = sample(Xoshiro(2), model, MH(), MCMCSerial(), 5, 1; chain_type=ct, initial_state=st, progress=false, verbose=false)
        (typeof(st).name.name, size(r))
    end)
    report("nostate/$tag", () -> loadstate(sample(Xoshiro(1), model, MH(), 5; chain_type=ct, progress=false, verbose=false)))
end

# A resumed NUTS run keeps its adapted step size and position.
report("resume-continuity", () -> begin
    c = sample(Xoshiro(1), model, NUTS(), 50; save_state=true, chain_type=Chains, progress=false, verbose=false)
    st = loadstate(c)
    st = st isa AbstractVector ? only(st) : st
    r = sample(Xoshiro(2), model, NUTS(), 5; initial_state=st, chain_type=Chains, progress=false, verbose=false)
    (c[:step_size][end], r[:step_size][1])
end)

# Emcee: one ensemble, and two ensembles.
for ct in (Chains, AbstractMCMC.SamplingOutput)
    tag = nameof(ct)
    report("emcee/$tag", () -> begin
        o = sample(Xoshiro(1), model, Emcee(4), 5; save_state=true, chain_type=ct, progress=false, verbose=false)
        st = loadstate(o)
        r = sample(Xoshiro(2), model, Emcee(4), 5; initial_state=st, chain_type=ct, progress=false, verbose=false)
        o2 = sample(Xoshiro(1), model, Emcee(4), MCMCSerial(), 5, 2; save_state=true, chain_type=ct, progress=false, verbose=false)
        st2 = loadstate(o2)
        r2 = sample(Xoshiro(2), model, Emcee(4), MCMCSerial(), 5, 2; initial_state=st2, chain_type=ct, progress=false, verbose=false)
        (size(o), typeof(st).name.name, size(r), typeof(st2).name.name, st2 isa AbstractVector ? length(st2) : 1, size(r2))
    end)
end

# SMC keeps its sweep statistics with MCMCChains.
report("smc/names", () -> begin
    c = sample(Xoshiro(1), model, SMC(), 20; chain_type=Chains, progress=false, verbose=false)
    (string.(names(c)), c.logevidence)
end)

# Generated quantities still work from the returned chain.
report("returned/Chains", () -> begin
    c = sample(Xoshiro(1), model, NUTS(), 5; chain_type=Chains, progress=false, verbose=false)
    size(returned(model, c))
end)
report("predict/Chains", () -> begin
    c = sample(Xoshiro(1), model, NUTS(), 5; chain_type=Chains, progress=false, verbose=false)
    p = predict(Xoshiro(3), m(Vector{Union{Missing,Float64}}(missing, 2)), c)
    (typeof(p).name.name, string.(names(p, :parameters)))
end)
report("predict/default", () -> begin
    c = sample(Xoshiro(1), model, NUTS(), 5; progress=false, verbose=false)
    p = predict(Xoshiro(3), m(Vector{Union{Missing,Float64}}(missing, 2)), c)
    typeof(p).name.name
end)
report("returned/default", () -> begin
    c = sample(Xoshiro(1), model, NUTS(), 5; progress=false, verbose=false)
    size(returned(model, c))
end)
report("pointwise/Chains", () -> begin
    c = sample(Xoshiro(1), model, NUTS(), 5; chain_type=Chains, progress=false, verbose=false)
    typeof(pointwise_loglikelihoods(model, c)).name.name
end)
report("pointwise/default", () -> begin
    c = sample(Xoshiro(1), model, NUTS(), 5; progress=false, verbose=false)
    typeof(pointwise_loglikelihoods(model, c)).name.name
end)
report("show/default", () -> begin
    c = sample(Xoshiro(1), model, NUTS(), 5; progress=false, verbose=false)
    first(replace(sprint(show, MIME"text/plain"(), c), '\n' => " | "), 300)
end)
println("DONE")
