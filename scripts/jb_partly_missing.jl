# Is an observed row of a partly missing matrix observed?
using JuliaBUGS, LogDensityProblems, Distributions, Graphs, MetaGraphsNext, Logging
using JuliaBUGS: @varname
Logging.disable_logging(Logging.Warn)
d = @bugs begin
    for i in 1:3
        Y[i, 1:2] ~ dmnorm(mu[1:2], P[1:2, 1:2])
    end
    mu[1:2] ~ dmnorm(m0[1:2], P[1:2, 1:2])
end
P, m0 = [1.0 0.0; 0.0 1.0], [0.0, 0.0]
for Y in ([1.0 2.0; 3.0 4.0; 5.0 6.0], [1.0 2.0; missing missing; 5.0 6.0], Union{Missing,Float64}[1.0 2.0; 3.0 4.0; 5.0 6.0])
    for (n, f) in ("graph" => identity, "generated" => m -> JuliaBUGS.set_evaluation_mode(m, JuliaBUGS.UseGeneratedLogDensityFunction()))
        r = try
            m = compile(d, (; Y, P, m0), (; mu=[0.5, 0.5]))
            string("eltype ", eltype(Y), " ", n, ": params ", JuliaBUGS.model_parameters(f(m)), " logp ", LogDensityProblems.dimension(m) == 2 ? LogDensityProblems.logdensity(f(m), [0.5, 0.5]) : "dimension $(LogDensityProblems.dimension(m))")
        catch e
            string("eltype ", eltype(Y), " ", n, ": ERR ", first(sprint(showerror, e), 200))
        end
        println("M ", r)
    end
end
want(rows) = logpdf(MvNormal([0.0, 0], [1.0 0; 0 1]), [0.5, 0.5]) + sum(logpdf(MvNormal([0.5, 0.5], [1.0 0; 0 1]), Float64.(r)) for r in rows)
println("M want all ", want([[1, 2], [3, 4], [5, 6]]), " rows 1 and 3 ", want([[1, 2], [5, 6]]))
multi = @bugs begin
    for i in 1:3
        n[i, 1:3] ~ dmulti(p[1:3], N[i])
    end
    p[1:3] ~ ddirich(a[1:3])
end
m = compile(multi, (; n=[1 2 3; missing missing missing; 2 2 2], N=[6, 6, 6], a=[1.0, 1, 1]))
println("M dmulti params ", JuliaBUGS.model_parameters(m), " observed ", [v for v in labels(m.g) if m.g[v].is_observed])
println("DONE")
