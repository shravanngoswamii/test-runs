# Smallest task stack a marginalized log density needs for N independent two-component
# mixture latents, each reaching its observation through a chain of deterministic nodes,
# against the closed form.
using JuliaBUGS, LogDensityProblems, Distributions

const SIZES_MIB = (1, 2, 4, 8, 16, 32, 64, 128, 256)

function smallest_stack(f)
    for mib in SIZES_MIB
        t = Task(f, mib * 2^20)
        schedule(t)
        ok = try
            fetch(t)
            true
        catch err
            overflow = err isa StackOverflowError ||
                (err isa TaskFailedException && t.result isa StackOverflowError)
            overflow || rethrow()
            false
        end
        ok && return mib
    end
    return nothing
end

def = @bugs begin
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

for (N, J) in ((300, 1), (300, 10), (600, 10))
    y = collect(range(-1, 2; length=N))
    model = JuliaBUGS.set_evaluation_mode(
        JuliaBUGS.settrans(JuliaBUGS.compile(def, (N=N, J=J, y=y)), true),
        JuliaBUGS.UseAutoMarginalization(),
    )
    mu = 0.4
    expected =
        logpdf(Normal(0, 1), mu) +
        sum(log(0.5 * pdf(Normal(mu, 1), v) + 0.5 * pdf(Normal(mu + 1, 1), v)) for v in y)
    f = () -> Base.invokelatest(LogDensityProblems.logdensity, model, [mu])
    mib = smallest_stack(f)
    task = Task(f, 2 * something(mib, 256) * 2^20)
    schedule(task)
    value = mib === nothing ? NaN : fetch(task)
    println("N=$N J=$J: $(length(model.graph_evaluation_data.sorted_nodes)) nodes, needs $mib MiB, value $value, expected $expected")
end
