# Checks how `@model` resolves a module's own `pow` and `phi`, and keyword values.
using JuliaBUGS, LogDensityProblems
module Own
using JuliaBUGS: @model
using Distributions: Normal
pow(x, y) = 100x
phi(x) = 100x
@model function onparam((; a, y))
    a ~ Normal(0, 1)
    y ~ Normal(pow(a, 2), 1)
end
@model function onparamphi((; a, y))
    a ~ Normal(0, 1)
    y ~ Normal(phi(a), 1)
end
@model function ondata((; c, a, y))
    c = pow(3, 2)
    a ~ Normal(0, 1)
    y ~ Normal(a + c, 1)
end
kw(x; flag=:a) = flag === :b ? 2x : x
end
function check(f, label)
    t = Threads.@spawn try f() catch e first(sprint(showerror, e), 300) end
    done = timedwait(() -> istaskdone(t), 120.0) === :ok
    println("== ", label, ": ", done ? fetch(t) : "TIMEOUT")
end
for name in (:onparam, :onparamphi, :ondata)
    check("$name graph vs generated at a = 0.5") do
        m = getfield(Own, name)((; y=1.0))
        g = JuliaBUGS.set_evaluation_mode(m, JuliaBUGS.UseGeneratedLogDensityFunction())
        (LogDensityProblems.logdensity(m, [0.5]), LogDensityProblems.logdensity(g, [0.5]),
         get(m.evaluation_env, :c, nothing))
    end
end
check("symbol keyword value") do
    f = Core.eval(Own, :(@model function sym((; a, y))
        a ~ Normal(0, 1)
        y ~ Normal(kw(a; flag=:b), 1)
    end))
    m = Base.invokelatest(f, (; y=1.0))
    Base.invokelatest(LogDensityProblems.logdensity, m, [0.5])
end
check("literal of data") do
    f = Core.eval(Own, :(@model function lit((; c, a, y))
        c[1:2] = [1, 2.5]
        a ~ Normal(0, 1)
        y ~ Normal(a + c[1], 1)
    end))
    string(Base.invokelatest(f, (; y=1.0)).evaluation_env)
end
exit(0)
