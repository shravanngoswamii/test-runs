# How compile time grows with model size, warm.
using JuliaBUGS, Logging
Logging.disable_logging(Logging.Warn)
med(v) = sort(v)[(length(v) + 1) ÷ 2]
backwards = @bugs begin
    for i in 1:n
        f[n + 2 - i] = f[n + 1 - i] + 1
    end
    f[1] = 1
    y ~ dnorm(f[n + 1], 1)
end
rw = @bugs begin
    x[1] ~ dnorm(0, 1)
    for i in 2:n
        x[i] ~ dnorm(x[i - 1], 1)
        y[i] ~ dnorm(x[i], 1)
    end
end
dense = @bugs begin
    for i in 1:n
        b[i] ~ dnorm(0, 1)
        y[i] ~ dnorm(inprod(X[i, 1:p], c[1:p]) + b[g[i]], 1)
    end
    for j in 1:p
        c[j] ~ dnorm(0, 1)
    end
end
cases = (("chain of data, backwards", backwards, n -> (; n, y=1.0), (100, 200, 400)), ("random walk", rw, n -> (; n, y=ones(n)), (500, 1000, 2000)), ("regression, p = 50", dense, n -> (; n, p=50, X=ones(n, 50), g=ones(Int, n), y=ones(n)), (500, 1000, 2000)))
for (name, d, data, ns) in cases
    compile(d, data(10))
    for n in ns
        x = data(n)
        t = med([(@elapsed compile(d, x)) for _ in 1:3])
        println("SCALE ", rpad(name, 26), " n = ", rpad(n, 5), " ", round(1000 * t; digits=1), " ms, ", round((@allocated compile(d, x)) / 2^20; digits=1), " MiB")
    end
end
println("DONE")
