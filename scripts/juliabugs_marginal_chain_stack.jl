# Smallest task stack a marginalized log density needs for N independent two-component
# mixture latents, against the closed form, and how long compiling takes.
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
    mu ~ Normal(0, 1)
    for i in 1:N
        z[i] ~ Bernoulli(0.5)
        m[i] = mu + z[i]
        y[i] ~ Normal(m[i], 1)
    end
end

for N in (250, 500, 1000, 2000)
    y = collect(range(-1, 2; length=N))
    t = @elapsed model = JuliaBUGS.set_evaluation_mode(
        JuliaBUGS.settrans(JuliaBUGS.compile(def, (N=N, y=y)), true),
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
    println("N=$N: compile $(round(t; digits=1)) s, needs $mib MiB, value $value, expected $expected")
end
