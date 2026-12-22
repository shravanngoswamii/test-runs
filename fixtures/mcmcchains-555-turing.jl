using Turing, MCMCChains, Random, LinearAlgebra, Pkg
println("Turing ", pkgversion(Turing), ", MCMCChains ", pathof(MCMCChains))
@model function f(p)
    x ~ Categorical([1 - p, p])
    y ~ MvNormal(zeros(x), I)
end
for s in 465:475
    r = try
        c = sample(Xoshiro(s), f(0.04), Prior(), MCMCSerial(), 10, 2; chain_type = MCMCChains.Chains, progress = false)
        n = Symbol("y[2]")
        string(names(c), "  ", n in names(c) ? [count(!ismissing, c[:, n, k]) for k in 1:2] : "",
            "  sections ", c.name_map, "  x=2: ", [count(==(2), c[:, :x, k]) for k in 1:2])
    catch e
        first(sprint(showerror, e), 200)
    end
    println(s, " ", r)
end
