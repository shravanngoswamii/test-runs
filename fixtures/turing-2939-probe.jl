using AbstractMCMC: AbstractMCMC, SamplingOutput
using DynamicPPL: DynamicPPL
using FlexiChains: FlexiChains
using LinearAlgebra: I
using Logging
using MCMCChains: MCMCChains
using Random
using StableRNGs: StableRNG
using Test: Test
using Turing

const LABEL = only(ARGS)
println("# ", LABEL, " | Julia ", VERSION, " | threads ", Threads.nthreads())
for p in (Turing, DynamicPPL, AbstractMCMC, FlexiChains, MCMCChains)
    println("# ", nameof(p), " ", pkgversion(p))
end
println("# AbstractPPL ", pkgversion(Turing.Inference.AbstractPPL))
Turing.setprogress!(false)

const VNC = Turing.Inference.DEFAULT_CHAIN_TYPE
short(e) = first(Base.split(sprint(showerror, e), '\n'))
function probe(f, name)
    line = try
        string(f())
    catch e
        "throws $(nameof(typeof(e))): $(short(e))"
    end
    println(rpad(name, 60), " | ", line)
    return nothing
end
r6(x) = x isa Real ? round(x; digits=6) : x
digest(v) = (v = Float64.(collect(v)); "n=$(length(v)) sum=$(r6(sum(v))) low=$(r6.(sort(v)[1:min(3, end)]))")
getp(d::DynamicPPL.ParamsWithStats, vn) = d.params[vn]

draws(c::FlexiChains.FlexiChain, vn) = vec(collect(c[vn]))
draws(c::MCMCChains.Chains, vn) = vec(collect(c[Symbol(vn)]))
draws(o::SamplingOutput, vn) = vec(map(d -> getp(d, vn), o.samples))
draws(v::AbstractVector, vn) = map(d -> getp(d, vn), v)
labels(c::FlexiChains.FlexiChain) = "iters=$(FlexiChains.iter_indices(c)) chains=$(FlexiChains.chain_indices(c))"
labels(c::MCMCChains.Chains) = "range=$(range(c)) size=$(size(c))"
labels(o::SamplingOutput) = "iterations=$(o.iterations) size=$(size(o))"
labels(v::AbstractVector) = "raw length=$(length(v))"
stat(c::FlexiChains.FlexiChain, s) = vec(collect(c[s]))
stat(c::MCMCChains.Chains, s) = vec(collect(c[s]))
stat(o::SamplingOutput, s) = vec(map(d -> d.stats[s], o.samples))
stat(v::AbstractVector, s) = map(d -> d.stats[s], v)
function chainsnames(c::MCMCChains.Chains)
    return "parameters=$(MCMCChains.names(c, :parameters)) internals=$(MCMCChains.names(c, :internals)) eltype=$(eltype(c.value))"
end

println("\n## SMC")
@model function coin(y)
    p ~ Beta(1, 1)
    for i in eachindex(y)
        y[i] ~ Bernoulli(p)
    end
end
cm = coin([1, 1, 0, 1, 0, 1, 1])
P = @varname(p)
for (cname, ct) in ["VNChain" => VNC, "Chains" => MCMCChains.Chains, "SamplingOutput" => SamplingOutput, "Any" => Any]
    probe("SMC N=40 $cname") do
        c = sample(StableRNG(1), cm, SMC(), 40; chain_type=ct)
        logz = unique(r6.(stat(c, :log_normalizing_constant)))
        ess = if c isa MCMCChains.Chains
            [r6(first(c[Symbol("ess_per_step[$i]")])) for i in 1:7]
        else
            r6.(first(stat(c, :ess_per_step)))
        end
        "$(labels(c)) p:$(digest(draws(c, P))) logZ=$(logz) ess=$(ess)"
    end
    probe("SMC MCMCSerial x2 N=20 $cname") do
        c = sample(StableRNG(2), cm, SMC(), MCMCSerial(), 20, 2; chain_type=ct)
        c isa AbstractVector ? "vector of $(length(c)) raw length=$(length(first(c)))" :
        "$(labels(c)) p:$(digest(draws(c, P))) logZ=$(unique(r6.(stat(c, :log_normalizing_constant))))"
    end
end
probe("SMC Chains column names") do
    chainsnames(sample(StableRNG(1), cm, SMC(), 40; chain_type=MCMCChains.Chains))
end
probe("SMC Chains discard=2 thin=3 range") do
    labels(sample(StableRNG(1), cm, SMC(), 40; chain_type=MCMCChains.Chains, discard_initial=2, thinning=3))
end
probe("PG(10) N=10 Chains column names") do
    c = sample(StableRNG(3), cm, PG(10), 10; chain_type=MCMCChains.Chains)
    "$(chainsnames(c)) p:$(digest(draws(c, P)))"
end

println("\n## sampler statistics into MCMCChains")
@model function vm()
    v ~ MvNormal(zeros(2), I)
    m ~ Normal()
end
model = vm()
struct StatSampler <: AbstractMCMC.AbstractSampler
    kind::Symbol
end
function statsfor(kind, it, chain)
    kind === :array && return (; acc=0.5, w=[100.0 + it, 200.0 + it])
    kind === :nested && return (; acc=0.5, inner=(a=1.0 * it, b=[3.0, 4.0]))
    kind === :matrix && return (; acc=0.5, M=[1.0 2.0; 3.0 4.0])
    kind === :ragged_iters && return (; acc=0.5, w=collect(1.0:it))
    kind === :ragged_chains && return (; acc=0.5, w=collect(1.0:(chain + 1)))
    kind === :collide && return (; acc=0.5, v=[100.0 + it, 200.0 + it])
    kind === :scalar_collide && return (; acc=0.5, m=999.0)
    kind === :dupname && return (; acc=0.5, var"w[1]"=5.0, w=[1.0, 2.0])
    kind === :missing && return (; acc=0.5, extra=missing)
    kind === :missing_with_array && return (; acc=missing, w=[1.0, 2.0])
    kind === :nothing && return (; acc=0.5, extra=nothing)
    kind === :symbol && return (; acc=0.5, reason=:ok)
    kind === :string && return (; acc=0.5, reason="ok")
    kind === :tuple && return (; acc=0.5, t=(1.0, 2.0))
    kind === :intvec && return (; acc=0.5, n=[1, 2])
    kind === :missingvec && return (; acc=0.5, mv=[1.0, missing])
    error("unknown kind")
end
function statdraw(model, spl, st)
    init = DynamicPPL.InitFromParams((v=[1.0 * st.it, 2.0 * st.it], m=3.0 * st.it))
    return DynamicPPL.ParamsWithStats(init, model, statsfor(spl.kind, st.it, st.chain); include_log_probs=false)
end
function AbstractMCMC.step(rng::AbstractRNG, model::DynamicPPL.Model, spl::StatSampler; chain_number=1, kwargs...)
    st = (it=1, chain=chain_number)
    return statdraw(model, spl, st), st
end
function AbstractMCMC.step(rng::AbstractRNG, model::DynamicPPL.Model, spl::StatSampler, st; kwargs...)
    st = (it=st.it + 1, chain=st.chain)
    return statdraw(model, spl, st), st
end
colvals(c, s) = s in names(c) ? r6.(vec(collect(c[s]))) : "absent"
kinds = [:array, :nested, :matrix, :ragged_iters, :ragged_chains, :collide, :scalar_collide, :dupname,
    :missing, :missing_with_array, :nothing, :symbol, :string, :tuple, :intvec, :missingvec]
for kind in kinds
    probe("Chains N=3 $kind") do
        c = sample(StableRNG(4), model, StatSampler(kind), 3; chain_type=MCMCChains.Chains)
        "$(chainsnames(c)) v[1]=$(colvals(c, Symbol("v[1]"))) m=$(colvals(c, :m))"
    end
end
for kind in [:array, :ragged_chains, :collide]
    probe("Chains MCMCSerial x2 N=3 $kind") do
        c = sample(StableRNG(4), model, StatSampler(kind), MCMCSerial(), 3, 2; chain_type=MCMCChains.Chains)
        "$(chainsnames(c)) v[1]=$(colvals(c, Symbol("v[1]"))) w[3]=$(colvals(c, Symbol("w[3]")))"
    end
end
for kind in [:array, :collide, :string]
    probe("VNChain N=3 $kind") do
        c = sample(StableRNG(4), model, StatSampler(kind), 3)
        "$(labels(c)) v[1]=$(r6.(draws(c, @varname(v[1])))) keys=$(sort!(string.(collect(keys(c)))))"
    end
end
probe("Chains collide: values in :parameters") do
    c = sample(StableRNG(4), model, StatSampler(:collide), 3; chain_type=MCMCChains.Chains)
    p = MCMCChains.get_sections(c, :parameters)
    "$(names(p)) => $(r6.(vec(collect(p.value[:, :, 1]))))"
end
probe("Chains collide: predict/returned use") do
    c = sample(StableRNG(4), model, StatSampler(:collide), 3; chain_type=MCMCChains.Chains)
    r = returned(model, c)
    "returned=$(size(r)) logjoint=$(r6.(vec(logjoint(model, c))))"
end

println("\n## post_sample_hook")
const HOOKS = String[]
hookinfo(c) = "$(nameof(typeof(c)))$(applicable(size, c) ? size(c) : "")"
Turing.Inference.post_sample_hook(c::FlexiChains.FlexiChain, ::MH; verbose=true, kwargs...) =
    push!(HOOKS, "MH:FlexiChain$(size(c)):verbose=$verbose")
Turing.Inference.post_sample_hook(c::MCMCChains.Chains, ::MH; verbose=true, kwargs...) =
    push!(HOOKS, "MH:Chains$(size(c)):verbose=$verbose")
Turing.Inference.post_sample_hook(c, ::Emcee; verbose=true, kwargs...) =
    push!(HOOKS, "Emcee:$(hookinfo(c)):verbose=$verbose")
Turing.Inference.post_sample_hook(c::SamplingOutput, ::PG; verbose=true, kwargs...) =
    push!(HOOKS, "PG:SamplingOutput$(size(c)):verbose=$verbose")
hookrun(f) = (empty!(HOOKS); f(); "calls=$(length(HOOKS)) $(join(HOOKS, ' '))")
for (sname, spl) in ["MH" => MH(), "Emcee(3)" => Emcee(3), "PG(5)" => PG(5)]
    for (cname, ct) in ["VNChain" => VNC, "Chains" => MCMCChains.Chains, "SamplingOutput" => SamplingOutput, "Any" => Any]
        probe("hook $sname N=4 $cname") do
            hookrun(() -> sample(StableRNG(5), cm, spl, 4; chain_type=ct))
        end
        probe("hook $sname MCMCSerial x2 N=4 $cname") do
            hookrun(() -> sample(StableRNG(5), cm, spl, MCMCSerial(), 4, 2; chain_type=ct))
        end
    end
    probe("hook $sname N=4 verbose=false") do
        hookrun(() -> sample(StableRNG(5), cm, spl, 4; verbose=false))
    end
end
probe("hook RepeatSampler(MH(), 2) N=3 VNChain") do
    hookrun(() -> sample(StableRNG(5), cm, RepeatSampler(MH(), 2), 3))
end
probe("hook RepeatSampler(MH(), 2) MCMCThreads x2 N=3 Chains") do
    hookrun(() -> sample(StableRNG(5), cm, RepeatSampler(MH(), 2), MCMCThreads(), 3, 2; chain_type=MCMCChains.Chains))
end

println("\n## divergence warnings")
@model function f()
    x ~ Normal()
    if x < 0
        @addlogprob! -Inf
        return nothing
    end
end
function divergence_warnings(g)
    logger = Test.TestLogger(; min_level=Logging.Warn)
    result = with_logger(g, logger)
    msgs = [string(r.message) for r in logger.logs if occursin("divergent", string(r.message))]
    return result, [parse(Int, match(r"There were (\d+)", m)[1]) for m in msgs]
end
ndiv(c::FlexiChains.FlexiChain) = Int(sum(skipmissing(vec(collect(c[FlexiChains.Extra(:numerical_error)])))))
ndiv(c::MCMCChains.Chains) = Int(sum(skipmissing(vec(collect(c[:numerical_error])))))
ndiv(o::SamplingOutput) = count(d -> get(d.stats, :numerical_error, false), o.samples)
ndiv(v::AbstractVector{<:DynamicPPL.ParamsWithStats}) = count(d -> get(d.stats, :numerical_error, false), v)
ndiv(v::AbstractVector) = sum(ndiv, v)
for (sname, spl) in ["HMC(0.1,5)" => HMC(0.1, 5), "NUTS(50,0.65)" => NUTS(50, 0.65), "RepeatSampler(HMC,2)" => RepeatSampler(HMC(0.1, 5), 2)]
    for (cname, ct) in ["VNChain" => VNC, "Chains" => MCMCChains.Chains, "SamplingOutput" => SamplingOutput, "Any" => Any]
        for (ename, run) in [
            "N=200" => (v -> sample(StableRNG(6), f(), spl, 200; chain_type=ct, verbose=v)),
            "MCMCSerial x2" => (v -> sample(StableRNG(6), f(), spl, MCMCSerial(), 200, 2; chain_type=ct, verbose=v)),
            "MCMCThreads x2" => (v -> sample(StableRNG(6), f(), spl, MCMCThreads(), 200, 2; chain_type=ct, verbose=v)),
        ]
            probe("divergence $sname $ename $cname") do
                c, w = divergence_warnings(() -> run(true))
                _, wq = divergence_warnings(() -> run(false))
                "warnings=$(w) total_in_output=$(ndiv(c)) verbose=false warnings=$(wq)"
            end
        end
    end
end

println("\n## labels, timing, loadstate")
probe("MH N=3 discard=2 thin=3 Chains") do
    c = sample(StableRNG(7), cm, MH(), 3; chain_type=MCMCChains.Chains, discard_initial=2, thinning=3)
    "$(labels(c)) start_time=$(haskey(c.info, :start_time)) stop_time=$(haskey(c.info, :stop_time))"
end
probe("MH N=3 discard=2 thin=3 VNChain") do
    c = sample(StableRNG(7), cm, MH(), 3; discard_initial=2, thinning=3)
    "$(labels(c)) sampling_time=$(any(!ismissing, FlexiChains.sampling_time(c)))"
end
probe("loadstate Chains save_state") do
    c = sample(StableRNG(7), cm, MH(), 3; chain_type=MCMCChains.Chains, save_state=true)
    nameof(typeof(loadstate(c)))
end
probe("loadstate Chains without state") do
    loadstate(sample(StableRNG(7), cm, MH(), 3; chain_type=MCMCChains.Chains))
end
probe("loadstate SamplingOutput") do
    loadstate(sample(StableRNG(7), cm, MH(), 3; chain_type=SamplingOutput, save_state=true))
end
println("\n# done")
