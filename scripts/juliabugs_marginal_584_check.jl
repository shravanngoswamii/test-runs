# For JuliaBUGS #584: exact values, smallest task stack and time of a marginalized log
# density, its ForwardDiff gradient and latent recovery. Run on each revision and diff.
using JuliaBUGS, LogDensityProblems, Random, ADTypes, ForwardDiff, Statistics

const SIZES_KIB = (64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 262144)

function fits(f, kib)
    t = Task(f, kib * 1024)
    schedule(t)
    try
        fetch(t)
        return true
    catch err
        overflow =
            err isa StackOverflowError ||
            (err isa TaskFailedException && t.result isa StackOverflowError)
        overflow || rethrow()
        return false
    end
end
function smallest_stack(f)
    i = findfirst(kib -> fits(f, kib), SIZES_KIB)
    return i === nothing ? "over $(last(SIZES_KIB))" : string(SIZES_KIB[i])
end
function in_big_task(f)
    t = Task(f, 2^30)
    schedule(t)
    return fetch(t)
end

bits(x::Float64) = string(reinterpret(UInt64, x); base=16, pad=16)
bits(v::AbstractVector) = string(hash(map(x -> reinterpret(UInt64, Float64(x)), v)); base=16)
function latent_bits(m, env)
    names = sort!([string(vn) for (i, vn) in enumerate(m.graph_evaluation_data.sorted_nodes)
        if m.marginalization_cache.node_types[i] == :discrete_finite])
    vals = Any[]
    for (i, vn) in enumerate(m.graph_evaluation_data.sorted_nodes)
        m.marginalization_cache.node_types[i] == :discrete_finite || continue
        push!(vals, string(vn) => JuliaBUGS.AbstractPPL.getvalue(env, vn))
    end
    return string(hash(sort!(vals; by=first)); base=16) * " of $(length(names))"
end
function median_time(f; n=7)
    f()
    ts = [@elapsed f() for _ in 1:n]
    return round(1e3 * median(ts); digits=3), @allocated f()
end

marginal(model) = JuliaBUGS.set_evaluation_mode(
    JuliaBUGS.settrans(model, true), JuliaBUGS.UseAutoMarginalization()
)

models = Pair{String,Any}[]
function add!(build, name)
    try
        # A model without initial values draws them when it compiles.
        Random.seed!(584)
        push!(models, name => build())
    catch err
        println("== $name: does not compile: ", first(split(sprint(showerror, err), '\n')))
    end
end

independent = @bugs begin
    for i in 1:N
        z[i] ~ dbern(0.5)
        y[i] ~ dnorm(mu + z[i], 1)
    end
    mu ~ dnorm(0, 0.01)
end
add!("independent N=5000") do
    N = 5000
    compile(independent, (; N, y=collect(range(-2, 3; length=N))))
end

chain = @bugs begin
    mu ~ dnorm(0, 1)
    for i in 1:N
        z[i] ~ dbern(0.5)
        a[i, 1] = mu + z[i]
        for j in 2:J
            a[i, j] = a[i, j - 1] * 1
        end
        y[i] ~ dnorm(a[i, J], 1)
    end
end
for (N, J) in ((600, 10), (2000, 3))
    add!("chain N=$N J=$J") do
        t = @elapsed m = compile(chain, (; N, J, y=collect(range(-1, 2; length=N))))
        println("compile chain N=$N J=$J: $(round(t; digits=1)) s")
        m
    end
end

hmm = @bugs begin
    for k in 1:K
        mu[k] ~ dnorm(0, 0.1)
    end
    z[1] ~ dcat(p0[1:K])
    y[1] ~ dnorm(mu[z[1]], 1)
    for t in 2:T
        z[t] ~ dcat(P[z[t - 1], 1:K])
        y[t] ~ dnorm(mu[z[t]], 1)
    end
end
add!("hmm K=3 T=400") do
    K, T = 3, 400
    P = [0.8 0.1 0.1; 0.2 0.7 0.1; 0.1 0.3 0.6]
    y = [sin(t / 7) * 2 + (t % 5) / 5 for t in 1:T]
    compile(hmm, (; K, T, P, p0=fill(1 / 3, 3), y))
end

coupled = @bugs begin
    mu ~ dnorm(0, 1)
    for i in 1:M
        z[i] ~ dbern(0.3)
    end
    s = sum(z[1:M])
    y ~ dnorm(mu + s, 1)
end
add!(() -> compile(coupled, (; M=10, y=3.5)), "coupled M=10")
add!("cervix") do
    ex = JuliaBUGS.BUGSExamples.cervix
    compile(ex.model_def, ex.data, ex.inits)
end

println("Julia ", VERSION)
for (name, model) in models
    m = marginal(model)
    g = JuliaBUGS.BUGSModelWithGradient(m, AutoForwardDiff())
    x = JuliaBUGS.getparams(m)
    x2 = x .+ 0.37
    logp = () -> Base.invokelatest(LogDensityProblems.logdensity, m, x)
    grad = () -> Base.invokelatest(LogDensityProblems.logdensity_and_gradient, g, x)
    rec = () -> Base.invokelatest(
        JuliaBUGS.Model._sample_discrete_latents!!, Random.Xoshiro(1), m, m.evaluation_env
    )
    println("== $name: $(length(m.graph_evaluation_data.sorted_nodes)) nodes, ",
        "$(m.marginalization_cache.n_discrete_finite) discrete, $(length(x)) parameters")
    v1 = in_big_task(logp)
    v2 = in_big_task(() -> Base.invokelatest(LogDensityProblems.logdensity, m, x2))
    gv = in_big_task(grad)
    println("  value logdensity $(bits(v1)) $(bits(v2)) = $v1")
    println("  value gradient $(bits(gv[1])) $(bits(gv[2]))")
    println("  value recovery $(latent_bits(m, in_big_task(rec)))")
    for (what, f) in ("logdensity" => logp, "gradient" => grad, "recovery" => rec)
        println("  stack $what $(smallest_stack(f)) KiB")
    end
    for (what, f) in ("logdensity" => logp, "gradient" => grad, "recovery" => rec)
        ms, bytes = in_big_task(() -> median_time(f))
        println("  time $what $ms ms $(round(bytes / 2^20; digits=2)) MiB")
    end
end
