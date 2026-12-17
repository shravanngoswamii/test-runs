using DynamicPPL: DynamicPPL
using MCMCChains: MCMCChains
using StableRNGs: StableRNG
using Turing

println("# ", only(ARGS), " | Julia ", VERSION, " | Turing ", pkgversion(Turing))
Turing.setprogress!(false)

short(e) = first(Base.split(sprint(showerror, e), '\n'))
function probe(f, name)
    line = try
        string(f())
    catch e
        "throws $(nameof(typeof(e))): $(short(e))"
    end
    println(rpad(name, 58), " | ", line)
    return nothing
end

r6(x) = round(x; digits=6)
stepsizes(v) = [r6(get(d.stats, :step_size, NaN)) for d in v]

@model function demo(x)
    s ~ InverseGamma(2, 3)
    m ~ Normal(0, sqrt(s))
    for i in eachindex(x)
        x[i] ~ Normal(m, sqrt(s))
    end
end
model = demo([1.5, 2.0])
isdone(rng, model, spl, samples, state, i; kwargs...) = i >= 8
init = DynamicPPL.InitFromUniform()

for (name, spl, kw) in [
    ("NUTS(5,0.8)", NUTS(5, 0.8), (;)),
    ("NUTS(5,0.8) discard_adapt=false", NUTS(5, 0.8), (; discard_adapt=false)),
    ("NUTS(0.8) nadapts=5", NUTS(0.8), (; nadapts=5)),
    ("NUTS(0.8) nadapts=5 discard_adapt=false", NUTS(0.8), (; nadapts=5, discard_adapt=false)),
    ("NUTS()", NUTS(), (;)),
    ("HMCDA(5,0.65,0.3)", HMCDA(5, 0.65, 0.3), (;)),
]
    probe("fresh isdone $name") do
        v = sample(StableRNG(3), model, spl, isdone; chain_type=Any, initial_params=init, kw...)
        "length=$(length(v)) step_size=$(stepsizes(v))"
    end
    probe("fresh N=7 $name") do
        v = sample(StableRNG(3), model, spl, 7; chain_type=Any, initial_params=init, kw...)
        "length=$(length(v)) step_size=$(stepsizes(v))"
    end
end

fresh = sample(StableRNG(4), model, NUTS(5, 0.8), 10; chain_type=MCMCChains.Chains, save_state=true)
st = loadstate(fresh)
println("fresh run i=", st.i, " last step_size=", r6(fresh[:step_size][end]))
for (name, spl, kw) in [
    ("NUTS(5,0.8)", NUTS(5, 0.8), (;)),
    ("NUTS(30,0.8)", NUTS(30, 0.8), (;)),
    ("NUTS(0.8) nadapts=30", NUTS(0.8), (; nadapts=30)),
    ("NUTS()", NUTS(), (;)),
]
    probe("resumed isdone $name") do
        v = sample(StableRNG(5), model, spl, isdone; chain_type=Any, initial_state=st, kw...)
        "length=$(length(v)) step_size=$(stepsizes(v))"
    end
    probe("resumed N=7 $name") do
        v = sample(StableRNG(5), model, spl, 7; chain_type=Any, initial_state=st, kw...)
        "length=$(length(v)) step_size=$(stepsizes(v))"
    end
end
