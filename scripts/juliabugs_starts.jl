# For each bundled example: how many draws does a finite start take, with and without its initial values?
using JuliaBUGS, ADTypes, Mooncake, LogDensityProblems, Random
using JuliaBUGS.Model: draw_initial_params, find_initial_params, BUGSModelWithGradient

const SEEDS = 1:10
const EXAMPLES = collect(pairs(merge(JuliaBUGS.BUGSExamples.VOLUME_1, JuliaBUGS.BUGSExamples.VOLUME_2)))

function draws_needed(rng, model; limit=1000)
    for n in 1:limit
        θ = draw_initial_params(rng, model.base_model)
        logp, grad = LogDensityProblems.logdensity_and_gradient(model, θ)
        isfinite(logp) && all(isfinite, grad) && return n
    end
    return limit + 1
end

function check(name, ex, label, inits)
    threw, counts, message = 0, Int[], ""
    adtype = AutoMooncake(; config=nothing)
    prepared = nothing
    for seed in SEEDS
        Random.seed!(seed)
        base = try
            compile(ex.model_def, ex.data, inits)
        catch e
            threw += 1
            message = first(sprint(showerror, e), 90)
            continue
        end
        prepared = try
            BUGSModelWithGradient(JuliaBUGS.set_evaluation_mode(base, JuliaBUGS.UseGeneratedLogDensityFunction()), adtype)
        catch e
            println("RESULT ", rpad(name, 26), rpad(label, 10), " no gradient: ", first(sprint(showerror, e), 120))
            return nothing
        end
        push!(counts, Base.invokelatest(draws_needed, Xoshiro(seed), prepared))
        # One preparation is enough to see a start that never varies.
        isempty(inits) || break
    end
    println("RESULT ", rpad(name, 26), rpad(label, 10), " compile threw ", threw, "/", length(SEEDS), "  draws ", counts, threw > 0 ? "  " * message : "")
    return nothing
end

for (i, (name, ex)) in enumerate(EXAMPLES)
    mod1(i, 4) == PART || continue
    t = @elapsed begin
        check(name, ex, "no inits", NamedTuple())
        check(name, ex, "inits", ex.inits)
    end
    println("TIME ", name, " ", round(t; digits=1))
end
