# Checks the claims in the draft reviews of JuliaBUGS #606, #607 and #608.
using JuliaBUGS

function check(f, label)
    print("== ", label, ": ")
    t = Threads.@spawn try
        f()
    catch e
        first(sprint(showerror, e), 400)
    end
    timedwait(() -> istaskdone(t), 90.0) === :ok || return println("TIMEOUT after 90 s")
    println(fetch(t))
end

check("warm up") do
    compile((@bugs "model { x ~ dnorm(0, 1) }"), (;))
    "ok"
end

check("606: partly missing rows, parameters") do
    Y = [1.0 2.0; missing missing; 5.0 6.0]
    m = compile(
        (@bugs "model { for (i in 1:3) { Y[i, 1:2] ~ dmnorm(mu[1:2], T[1:2, 1:2]) } }"),
        (; Y, mu=[0.0, 0.0], T=[1.0 0.0; 0.0 1.0]),
    )
    string(JuliaBUGS.Model.parameters(m))
end

check("608: comment before an operator") do
    string((@bugs "model {\nmu <- alpha # intercept\n  - beta * t\nalpha ~ dnorm(0, 1)\n}").model_def)
end

check("608: whitespace before a call") do
    string(JuliaBUGS.Parser.to_julia_program("model { x <- exp (a) }"))
end

check("608: text after the model") do
    string(JuliaBUGS.Parser.to_julia_program("model { x <- a }\ny <- b"))
end

check("608: a.b next to a_b") do
    string(JuliaBUGS.Parser.to_julia_program("model { a.b <- 1\n a_b <- 2 }"))
end

module Own
using JuliaBUGS
using JuliaBUGS.BUGSPrimitives: dnorm
pow(x, y) = 100x
const SOURCES = (
    literal=:(@model function literal((; c, y))
        c[1:2] = [1, 2.5]
        y ~ dnorm(c[1], 1)
    end),
    kwbool=:(@model function kwbool((; a, y))
        a ~ dnorm(0, 1)
        y ~ Normal(a, 1; check_args=false)
    end),
    ownpow=:(@model function ownpow((; c, y))
        c = pow(3, 2)
        y ~ dnorm(c, 1)
    end),
)
end

Core.eval(Own, :(using JuliaBUGS: @model))
Core.eval(Own, :(using Distributions: Normal))
for name in (:kwbool, :ownpow)
    check("607: $name") do
        f = Core.eval(Own, Own.SOURCES[name])
        m = Base.invokelatest(f, (;))
        string(m.evaluation_env)
    end
end

check("606/607: z[1:2] = inputs[1:2] compiles") do
    m = compile(
        (@bugs "model { z[1:2] <- inputs[1:2]\n y ~ dnorm(z[1], 1) }"), (; inputs=[1.0, 2.0])
    )
    string(m.evaluation_env)
end

check("607: array literal of data compiles") do
    f = Core.eval(Own, Own.SOURCES.literal)
    string(Base.invokelatest(f, (;)).evaluation_env)
end
exit(0)
