# Does #606 change any result, or anything a user can see?
using JuliaBUGS, LogDensityProblems, Distributions, Graphs, MetaGraphsNext, Logging, Serialization, LinearAlgebra
using JuliaBUGS: @varname
Logging.disable_logging(Logging.Warn)
short(e) = first(replace(sprint(showerror, e), "\n" => " / "), 300)
function show_case(f, name)
    r = try
        f()
    catch e
        string("ERR ", nameof(typeof(e)), ": ", short(e))
    end
    println("P ", rpad(name, 42), " ", r)
end
desc(m) = string("params ", JuliaBUGS.model_parameters(m), " logp ", round(LogDensityProblems.logdensity(m, JuliaBUGS.getparams(m)); digits=10),
    " edges ", sort!([string(a, "->", b) for (a, b) in edge_labels(m.g)]))
env(m, ks...) = string([k => getproperty(m.evaluation_env, k) for k in ks])

repeated = @bugs begin
    for i in 1:2
        x ~ dnorm(mu[i], 1)
        mu[i] ~ dnorm(0, 1)
    end
end
show_case("repeated scalar ~ in a loop") do
    m = compile(repeated, (; x=0.0), (; mu=[1.0, 2.0]))
    string(desc(m), " loop_vars ", m.g[@varname(x)].loop_vars)
end
show_case("repeated scalar ~, generated") do
    m = compile(repeated, (; x=0.0), (; mu=[1.0, 2.0]))
    string(desc(JuliaBUGS.set_evaluation_mode(m, JuliaBUGS.UseGeneratedLogDensityFunction())))
end
repeated_unobserved = @bugs begin
    for i in 1:2
        x ~ dnorm(mu[i], 1)
        mu[i] ~ dnorm(0, 1)
    end
    y ~ dnorm(x, 1)
end
show_case("repeated scalar ~, unobserved") do
    desc(compile(repeated_unobserved, (; y=0.0), (; mu=[1.0, 2.0], x=0.5)))
end
repeated_det = @bugs begin
    for i in 1:2
        x = b[i] + 1
        b[i] ~ dnorm(0, 1)
    end
    y ~ dnorm(x, 1)
end
show_case("repeated scalar =") do
    m = compile(repeated_det, (; y=0.0), (; b=[1.0, 2.0]))
    string(desc(m), " ", env(m, :x))
end
repeated_data = @bugs begin
    for i in 1:2
        x = b + i
    end
    b = 3
    y ~ dnorm(x, 1)
end
show_case("repeated scalar = of data") do
    m = compile(repeated_data, (; y=2.0)); string(desc(m), " ", env(m, :x, :b))
end
partly = @bugs begin
    for i in 1:3
        Y[i, 1:2] ~ dmnorm(mu[1:2], P[1:2, 1:2])
    end
    mu[1:2] ~ dmnorm(m0[1:2], P[1:2, 1:2])
end
for (n, Y) in ("all" => [1.0 2.0; 3.0 4.0; 5.0 6.0], "row 2 missing" => [1.0 2.0; missing missing; 5.0 6.0], "row 2 half missing" => [1.0 2.0; missing 4.0; 5.0 6.0])
    show_case("dmnorm rows, " * n) do
        m = compile(partly, (; Y, P=[1.0 0.0; 0.0 1.0], m0=[0.0, 0.0]), (; mu=[0.5, 0.5]))
        string("params ", JuliaBUGS.model_parameters(m), " observed ", [v for v in labels(m.g) if m.g[v].is_observed])
    end
    show_case("dmnorm rows, " * n * ", density") do
        m = compile(partly, (; Y, P=[1.0 0.0; 0.0 1.0], m0=[0.0, 0.0]), merge((; mu=[0.5, 0.5]), n == "row 2 missing" ? (; Y=[missing missing; 1.5 2.5; missing missing]) : (;)))
        LogDensityProblems.logdensity(m, JuliaBUGS.getparams(m))
    end
end
chain = @bugs begin
    s = sum(z[1:3])
    for i in 1:3
        z[i] = w[i] * 2
        w[i] = v[4 - i] + 1
    end
    t = z[k] + s
    k = 2
    y ~ dnorm(t, 1)
end
show_case("transformed data out of order") do
    m = compile(chain, (; v=[1, 2, 3], y=1.0)); string(desc(m), " ", env(m, :s, :z, :w, :t, :k))
end
fib = @bugs begin
    for i in 1:n
        f[n + 3 - i] = f[n + 2 - i] + f[n + 1 - i]
    end
    f[1] = 1
    f[2] = 1
    y ~ dnorm(f[n + 2], 1)
end
show_case("long backwards chain") do
    m = compile(fib, (; n=60, y=1.0)); string(m.evaluation_env.f[end], " ", typeof(m.evaluation_env.f))
end
show_case("caller's data is left alone") do
    x = [missing, 2.0, missing]
    d = @bugs begin
        x[1] = 5 + a
        x[3] ~ dnorm(x[1], 1)
        x[2] ~ dnorm(0, 1)
    end
    m = compile(d, (; x, a=1.0), (; x=[missing, missing, 0.5]))
    string("data now ", x, " ", desc(m))
end
show_case("caller's definition is left alone") do
    d = @bugs begin
        for i in 1:N
            y[i] ~ dnorm(sum(b[:]), 1)
        end
        b[1:2] ~ dmnorm(m[:], P[:, :])
    end
    before = string(d.model_def)
    compile(d, (; N=2, y=[1.0, 2.0], m=[0.0, 0.0], P=[1.0 0; 0 1.0]))
    m = compile(d, (; N=1, y=[1.0], m=[0.0, 0.0], P=[1.0 0; 0 1.0]))
    string(string(d.model_def) == before, " ", desc(m))
end
for (n, P) in ("Symmetric" => Symmetric([2.0 0.5; 0.5 1.0]), "Adjoint" => [2.0 0.5; 0.5 1.0]', "Diagonal" => Diagonal([1.0, 2.0]), "Int32" => Int32[1 0; 0 1], "Bool" => [true false; false true], "Any" => Any[1.0 0.0; 0.0 1.0], "view" => view([1.0 0 0; 0 1.0 0; 0 0 1.0], 1:2, 1:2), "Float32" => Float32[1 0; 0 1])
    show_case("matrix data given as " * n) do
        desc(compile(@bugs(begin
            y[1:2] ~ dmnorm(m[1:2], P[1:2, 1:2])
            m[1:2] ~ dmnorm(z[1:2], P[1:2, 1:2])
            q = P[1, 1] + 1
            r ~ dnorm(q, 1)
        end), (; y=[1.0, 2.0], P, z=[0.0, 0.0]), (; m=[0.5, 0.5], r=0.0)))
    end
end
bad = [
    "undefined scalar" => (@bugs(begin; y ~ dnorm(mu, 1); end), (; y=1.0)),
    "undefined array" => (@bugs(begin; y ~ dnorm(mu[1], 1); end), (; y=1.0)),
    "index out of bounds, data" => (@bugs(begin; for i in 1:3; y[i] ~ dnorm(x[i], 1); end; end), (; y=[1.0, 2, 3], x=[1.0, 2])),
    "index out of bounds, lhs" => (@bugs(begin; for i in 1:3; y[i] ~ dnorm(0, 1); end; end), (; y=[1.0, 2])),
    "index zero" => (@bugs(begin; for i in 1:2; z[i] ~ dnorm(z0[i - 1], 1); end; end), (; z0=[1.0, 2])),
    "index zero, unobserved" => (@bugs(begin; for i in 1:2; z[i] ~ dnorm(w[i - 1], 1); w[i] ~ dnorm(0, 1); end; end), (;)),
    "assigned twice" => (@bugs(begin; x[1] ~ dnorm(0, 1); x[1] ~ dnorm(1, 1); end), (;)),
    "assigned twice, slices" => (@bugs(begin; x[1:2] ~ dmnorm(m[1:2], P[1:2, 1:2]); x[2] ~ dnorm(1, 1); end), (; m=[0.0, 0], P=[1.0 0; 0 1])),
    "logical and stochastic" => (@bugs(begin; x[1] ~ dnorm(0, 1); x[1] = a; a ~ dnorm(0, 1); end), (;)),
    "assign to data" => (@bugs(begin; x = 1; y ~ dnorm(x, 1); end), (; x=2, y=1.0)),
    "assign to data element" => (@bugs(begin; x[1] = 1; y ~ dnorm(x[1], 1); end), (; x=[2.0], y=1.0)),
    "loop bound not data" => (@bugs(begin; for i in 1:n; y[i] ~ dnorm(0, 1); end; n ~ dpois(3); end), (;)),
    "wrong number of indices" => (@bugs(begin; y ~ dnorm(x[1, 1], 1); end), (; y=1.0, x=[1.0, 2.0])),
    "cycle" => (@bugs(begin; a ~ dnorm(b, 1); b ~ dnorm(a, 1); end), (;)),
    "cycle of assignments" => (@bugs(begin; a = b + 1; b = a + 1; y ~ dnorm(a, 1); end), (; y=1.0)),
    "loop variable shadows data" => (@bugs(begin; for i in 1:2; y[i] ~ dnorm(i, 1); end; end), (; y=[1.0, 2.0], i=7)),
    "assign to loop variable" => (@bugs(begin; for i in 1:2; i = 3; y[i] ~ dnorm(0, 1); end; end), (; y=[1.0, 2.0])),
    "fractional index" => (@bugs(begin; y ~ dnorm(x[a], 1); end), (; y=1.0, x=[1.0, 2.0], a=1.5)),
    "empty loop" => (@bugs(begin; for i in 1:n; y[i] ~ dnorm(0, 1); end; z ~ dnorm(0, 1); end), (; n=0)),
    "colon on the left" => (@bugs(begin; x[:] ~ dmnorm(m[1:2], P[1:2, 1:2]); end), (; m=[0.0, 0], P=[1.0 0; 0 1])),
    "extra data" => (@bugs(begin; y ~ dnorm(0, 1); end), (; y=1.0, unused=[1, 2])),
    "NaN and Inf data" => (@bugs(begin; y ~ dnorm(a, 1); b = a + 1; z ~ dnorm(b, 1); end), (; y=1.0, a=Inf)),
]
for (n, (d, data)) in bad
    show_case(() -> desc(compile(d, data)), "error: " * n)
end
show_case("serialize round trip") do
    m = compile(chain, (; v=[1, 2, 3], y=1.0)); io = IOBuffer(); serialize(io, m); seekstart(io); desc(deserialize(io))
end
println("DONE")
