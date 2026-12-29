# Compile time (first and later calls) and evaluation time, for comparing two versions.
using JuliaBUGS, LogDensityProblems, ADTypes, Mooncake, ReverseDiff, DifferentiationInterface, Random, Logging
Logging.disable_logging(Logging.Warn)
V1, V2 = JuliaBUGS.BUGSExamples.VOLUME_1, JuliaBUGS.BUGSExamples.VOLUME_2
med(v) = sort(v)[(length(v) + 1) ÷ 2]
function repeat_call(f, θ, n)
    for _ in 1:n
        f(θ)
    end
end
function rate(f, θ)
    f(θ)
    n = 1
    while (@elapsed repeat_call(f, θ, n)) < 0.05
        n *= 2
    end
    return med([(@elapsed repeat_call(f, θ, n)) / n for _ in 1:7])
end
us(t) = string(round(1e6 * t; sigdigits=4), " us")
for (k, ex) in ((:rats, V1.rats), (:pumps, V1.pumps), (:seeds, V1.seeds), (:epil, V1.epil), (:lsat, V1.lsat), (:birats, V2.birats), (:hearts, V2.hearts), (:eyes, V2.eyes), (:schools, V2.schools))
    first_time = @elapsed m = compile(ex.model_def, ex.data, ex.inits)
    later = med([(@elapsed compile(ex.model_def, ex.data, ex.inits)) for _ in 1:5])
    θ = JuliaBUGS.getparams(m)
    println("SPEED ", rpad(k, 9), " compile first ", round(first_time; digits=2), " s, later ", round(1000 * later; digits=1), " ms")
    graph = JuliaBUGS.set_evaluation_mode(m, JuliaBUGS.UseGraph())
    println("SPEED ", rpad(k, 9), " graph density ", us(Base.invokelatest(rate, x -> LogDensityProblems.logdensity(graph, x), θ)))
    k === :schools && continue
    gen_t = @elapsed gen = JuliaBUGS.set_evaluation_mode(m, JuliaBUGS.UseGeneratedLogDensityFunction())
    println("SPEED ", rpad(k, 9), " switch to generated ", round(gen_t; digits=2), " s, density ", us(Base.invokelatest(rate, x -> LogDensityProblems.logdensity(gen, x), JuliaBUGS.getparams(gen))))
    if k in (:hearts, :eyes)
        marg = JuliaBUGS.set_evaluation_mode(m, JuliaBUGS.UseAutoMarginalization())
        θm = JuliaBUGS.getparams(marg)
        println("SPEED ", rpad(k, 9), " marginal density ", us(Base.invokelatest(rate, x -> LogDensityProblems.logdensity(marg, x), θm)))
        for (n, ad) in (("ReverseDiff", AutoReverseDiff()), ("Mooncake", AutoMooncake(; config=nothing)))
            t = @elapsed g = JuliaBUGS.BUGSModelWithGradient(marg, ad)
            t2 = @elapsed Base.invokelatest(LogDensityProblems.logdensity_and_gradient, g, θm)
            println("SPEED ", rpad(k, 9), " marginal gradient, ", n, ": prepare ", round(t; digits=1), " s, first ", round(t2; digits=1), " s, later ", us(Base.invokelatest(rate, x -> LogDensityProblems.logdensity_and_gradient(g, x), θm)))
        end
    else
        g = JuliaBUGS.BUGSModelWithGradient(graph, AutoReverseDiff())
        println("SPEED ", rpad(k, 9), " graph gradient, ReverseDiff ", us(Base.invokelatest(rate, x -> LogDensityProblems.logdensity_and_gradient(g, x), θ)))
    end
end
println("DONE")
