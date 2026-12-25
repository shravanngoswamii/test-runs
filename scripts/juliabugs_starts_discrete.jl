# Starts of NUTS on examples with discrete latents, summed out and not.
using JuliaBUGS, ADTypes, ForwardDiff, DifferentiationInterface, AdvancedHMC, AbstractMCMC, LogDensityProblems, Random
using JuliaBUGS.Model: draw_initial_params, BUGSModelWithGradient, getparams

const AD = AutoForwardDiff()
short(e) = first(sprint(showerror, e), 160)
attempt(f) = try f() catch e; "ERROR " * short(e) end

function draws_needed(rng, model; limit=1000)
    for n in 1:limit
        θ = draw_initial_params(rng, model.base_model)
        logp, grad = LogDensityProblems.logdensity_and_gradient(model, θ)
        isfinite(logp) && all(isfinite, grad) && return n
    end
    return limit + 1
end

for name in (:hearts, :biopsies, :eyes)
    ex = getfield(JuliaBUGS.BUGSExamples, :VOLUME_2)[name]
    for (label, inits) in ("no inits" => NamedTuple(), "inits" => ex.inits)
        counts = map(1:10) do seed
            Random.seed!(seed)
            attempt() do
                m = JuliaBUGS.set_evaluation_mode(compile(ex.model_def, ex.data, inits), JuliaBUGS.UseAutoMarginalization())
                Base.invokelatest(draws_needed, Xoshiro(seed), BUGSModelWithGradient(m, AD))
            end
        end
        println("RESULT ", name, " ", label, " summed out: draws ", counts)
    end
    Random.seed!(1)
    m = compile(ex.model_def, ex.data, ex.inits)
    run(model; kw...) = attempt() do
        draws = Base.invokelatest(AbstractMCMC.sample, Xoshiro(1), model, NUTS(0.8), 200; adtype=AD, n_adapts=100, progress=false, kw...)
        "ran, " * string(length(draws)) * " draws, distinct " * string(length(unique(d.params for d in draws)))
    end
    marginal = JuliaBUGS.set_evaluation_mode(m, JuliaBUGS.UseAutoMarginalization())
    println("RESULT ", name, " sample, summed out: ", run(marginal))
    println("RESULT ", name, " sample, default mode: ", run(m))
    println("RESULT ", name, " sample, default mode, old start: ", run(m; initial_params=randn(Xoshiro(1), length(getparams(m)))))
end
