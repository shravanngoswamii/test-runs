# One digest line per model: bundled examples, random models and edge cases.
# Run it on two JuliaBUGS versions and diff the logs.
using JuliaBUGS, Random, StableRNGs, SHA, LogDensityProblems, Logging
import MetaGraphsNext, Graphs
using JuliaBUGS: Model
const LDP = LogDensityProblems
Logging.disable_logging(Logging.Warn)

# SHARD "1/4" runs one part; the bundled examples and edge cases are in part 1.
const SHARD, SHARDS = parse.(Int, split(get(ENV, "SHARD", "1/1"), "/"))
const GENERATED = Ref(true)
strip_lines(x) = x
function strip_lines(e::Expr)
    args = Any[strip_lines(a) for a in e.args if !(a isa LineNumberNode)]
    return Expr(e.head, args...)
end
canon(x) = repr(x)
canon(x::AbstractArray) = string(eltype(x), size(x), "[", join(canon.(vec(collect(x))), ","), "]")
canon(x::AbstractFloat) = repr(round(Float64(x); sigdigits=12))
env_text(env) = join(sort([string(k, "=", canon(v)) for (k, v) in pairs(env)]), ";")
h(s) = bytes2hex(sha256(s))[1:10]
short(e) = replace(first(sprint(showerror, e), 170), "\n" => " ")

function parts(model)
    g = model.g
    vs = [MetaGraphsNext.label_for(g, i) for i in 1:Graphs.nv(g)]
    nodes = join([string(v, "|", (n = g[v]; (n.is_stochastic, n.is_observed, n.is_censored, sort(collect(n.node_args)), n.loop_vars)), "|", strip_lines(n.node_function_expr)) for v in vs], "\n")
    edges = join([string(e) for e in Graphs.edges(g.graph)], ",")
    gd = model.graph_evaluation_data
    data = string(gd.sorted_nodes, gd.sorted_parameters, gd.model_parameters, gd.generated_quantities, gd.variable_types)
    θ = JuliaBUGS.getparams(model)
    x = randn(StableRNG(1), length(θ))
    val(m, x) = try canon(LDP.logdensity(m, x)) catch e; "ERR " * string(nameof(typeof(e))) end
    graph = JuliaBUGS.set_evaluation_mode(model, JuliaBUGS.UseGraph())
    gen = GENERATED[] ? try JuliaBUGS.set_evaluation_mode(model, JuliaBUGS.UseGeneratedLogDensityFunction()) catch e; nothing end : nothing
    gen_text = gen === nothing || gen.log_density_computation_function === nothing ? "none" : string(strip_lines(gen.model_def))
    gen_order = gen === nothing ? "none" : string(gen.graph_evaluation_data.sorted_nodes)
    vals = [Base.invokelatest(val, graph, y) for y in (θ, x)]
    gvals = gen === nothing ? ["none"] : [Base.invokelatest(val, gen, y) for y in (x, 0.3 .* x)]
    return (; nodes, edges, env=env_text(model.evaluation_env), data, θ=canon(θ), vals=join(vals, ","), gen_text, gen_order, gvals=join(gvals, ","))
end

function digest(tag, build; verbose=false)
    Random.seed!(1)
    line = try
        p = Base.invokelatest(parts, Base.invokelatest(build))
        verbose ? join(["$k=$(length(v) > 400 ? h(v) : replace(v, "\n" => " // "))" for (k, v) in pairs(p)], "  ") :
        join(["$k=$(h(v))" for (k, v) in pairs(p)], " ")
    catch e
        "ERROR " * string(nameof(typeof(e))) * " " * short(e)
    end
    println("DIG ", tag, " ", line)
end

get(ENV, "BUNDLED", "0") == "1" && SHARD == 1 && for (v, vol) in (("V1", JuliaBUGS.BUGSExamples.VOLUME_1), ("V2", JuliaBUGS.BUGSExamples.VOLUME_2)), (k, ex) in pairs(vol)
    digest("$v.$k", () -> compile(ex.model_def, ex.data, ex.inits))
end

parse_bugs(s) = JuliaBUGS.Parser._bugs_string_input(s, true)

# Random models. Every variable reads only earlier ones, then the statements are shuffled,
# so chains of transformed data, indirect indices, slices and random effects all appear.
function random_model(seed)
    r = StableRNG(seed)
    N, K = rand(r, 2:4), rand(r, 2:3)
    data = Dict{Symbol,Any}(:N => N, :K => K, :x => round.(randn(r, N); digits=2), :M => round.(randn(r, N, K); digits=2),
        :perm => randperm(r, N), :one => 1, :s => 0.5)
    stmts = String[]
    scalars, vectors, matrices = ["s"], ["x"], ["M"]          # readable so far
    pick(v) = v[rand(r, 1:length(v))]
    num() = string(rand(r, 1:3))
    function term(i)                                            # i is a loop variable name or nothing
        c = rand(r, 1:9)
        idx = i === nothing ? string(rand(r, 1:2)) : i
        c == 1 && return pick(scalars)
        c == 2 && return num()
        c == 3 && return "$(pick(vectors))[$idx]"
        c == 4 && return "$(pick(vectors))[perm[$idx]]"
        c == 5 && return "sum($(pick(vectors))[])"
        c == 6 && return "mean($(pick(vectors))[1:N])"
        c == 7 && return "$(pick(matrices))[$idx, $(rand(r, 1:K))]"
        c == 8 && return "sum($(pick(matrices))[$idx, 1:K])"
        return "$(pick(vectors))[N - $idx + 1]"
    end
    expr(i) = rand(r) < 0.5 ? "$(term(i)) + $(term(i))" : rand(r) < 0.5 ? "$(term(i)) * $(term(i)) - $(num())" : "exp(-abs($(term(i))))"
    for n in 1:rand(r, 4:10)
        c = rand(r, 1:9)
        v = "v$n"
        if c == 1
            push!(stmts, "$v <- $(expr(nothing))"); push!(scalars, v)
        elseif c == 2
            push!(stmts, "for (i in 1:N) { $v[i] <- $(expr("i")) }"); push!(vectors, v)
        elseif c == 3
            push!(stmts, "for (i in 1:N) { for (j in 1:K) { $v[i, j] <- $(expr("i")) + j } }"); push!(matrices, v)
        elseif c == 4
            push!(stmts, "$v ~ dnorm($(expr(nothing)), 1)"); push!(scalars, v)
        elseif c == 5
            push!(stmts, "for (i in 1:N) { $v[i] ~ dnorm($(expr("i")), 2) }"); push!(vectors, v)
        elseif c == 6
            y = Vector{Union{Missing,Float64}}(round.(randn(r, N); digits=2))
            rand(r) < 0.6 && (y[rand(r, 1:N)] = missing)
            data[Symbol(v)] = any(ismissing, y) ? y : Float64.(y)
            push!(stmts, "for (i in 1:N) { $v[i] ~ dnorm($(expr("i")), 1) }"); push!(vectors, v)
        elseif c == 7
            push!(stmts, "$v[1] <- $(expr(nothing))\n for (j in 2:N) { $v[j] <- x[j] }") # `$v[2:N] <- x[2:N]` never returns on main; push!(vectors, v)
        elseif c == 8
            push!(stmts, "$v ~ dgamma(2, 1 + abs($(term(nothing))))"); push!(scalars, v)
        else
            push!(stmts, "for (i in 1:N) { $v[perm[i]] <- $(expr("i")) }"); push!(vectors, v)
        end
    end
    push!(stmts, "obs ~ dnorm($(expr(nothing)), 1)"); data[:obs] = 0.7
    shuffle!(r, stmts)
    text = "model {\n" * join(stmts, "\n") * "\n}"
    return text, NamedTuple(data)
end
for seed in SHARD:SHARDS:parse(Int, get(ENV, "N_RANDOM", "600"))
    GENERATED[] = seed <= 100 # building the generated function is the slow part
    text, data = random_model(seed)
    digest("R$seed", () -> compile(parse_bugs(text), data))
end

edge = [
    "partly missing rows" => ("model { for (i in 1:3) { Y[i, 1:2] ~ dmnorm(mu[1:2], P[1:2, 1:2]) }\n mu[1] ~ dnorm(0, 1)\n mu[2] ~ dnorm(0, 1) }",
        (; Y=[1.0 2.0; missing missing; 0.5 0.1], P=[1.0 0.0; 0.0 1.0])),
    "partly missing row" => ("model { for (i in 1:2) { Y[i, 1:2] ~ dmnorm(mu[1:2], P[1:2, 1:2]) }\n mu[1] ~ dnorm(0, 1)\n mu[2] ~ dnorm(0, 1) }",
        (; Y=[1.0 missing; 0.5 0.1], P=[1.0 0.0; 0.0 1.0])),
    "slice of part-missing data on the right" => ("model { z <- sum(x[1:2])\n x[3] ~ dnorm(0, 1)\n y ~ dnorm(z + x[3], 1) }", (; x=[1.0, 2.0, missing], y=1.0)),
    "slice of computed array" => ("model { a[1] <- 1\n a[2] <- 2\n z <- sum(a[1:2])\n y ~ dnorm(z, 1) }", (; y=1.0)),
    "part of computed array" => ("model { a[1] <- 1\n a[2] ~ dnorm(0, 1)\n z <- a[1] + 1\n y ~ dnorm(z + a[2], 1) }", (; y=1.0)),
    "whole matrix written by rows" => ("model { for (i in 1:2) { A[i, 1:2] <- B[i, 1:2] }\n y ~ dnorm(sum(A[1:2, 1:2]), 1) }", (; B=[1.0 2.0; 3.0 4.0], y=1.0)),
    "scalar repeated in a loop" => ("model { for (i in 1:2) { x ~ dnorm(mu[i], 1)\n mu[i] ~ dnorm(0, 1) } }", (; x=0.0)),
    "computed scalar repeated in a loop" => ("model { for (i in 1:3) { x <- b + i }\n b <- 3\n y ~ dnorm(x, 1) }", (; y=2.0)),
    "random scalar repeated in a loop" => ("model { for (i in 1:3) { x <- b + i }\n b ~ dnorm(0, 1)\n y ~ dnorm(x, 1) }", (; y=2.0)),
    "both kinds, computable" => ("model { x <- 1 + a\n x ~ dnorm(0, 1) }", (; a=1.0)),
    "both kinds, not computable" => ("model { x <- 1 + a\n x ~ dnorm(0, 1)\n a ~ dnorm(0, 1) }", (;)),
    "both kinds in an array" => ("model { for (i in 1:2) { x[i] <- log(d[i])\n x[i] ~ dnorm(m, 1) }\n m ~ dnorm(0, 1) }", (; d=[1.0, 2.0])),
    "assigned twice" => ("model { x[1] <- 1\n for (i in 1:2) { x[i] <- 2 } }", (;)),
    "assigned twice, scalar" => ("model { x <- 1\n x <- 2 }", (;)),
    "undefined scalar" => ("model { y ~ dnorm(q, 1) }", (; y=1.0)),
    "undefined array" => ("model { y ~ dnorm(q[1], 1) }", (; y=1.0)),
    "undefined element" => ("model { q[1] ~ dnorm(0, 1)\n q[3] ~ dnorm(0, 1)\n y ~ dnorm(q[2], 1) }", (; y=1.0)),
    "out of bounds" => ("model { y ~ dnorm(x[4], 1) }", (; x=[1.0, 2.0], y=1.0)),
    "index zero" => ("model { y ~ dnorm(x[0], 1) }", (; x=[1.0, 2.0], y=1.0)),
    "unknown loop bound" => ("model { for (i in 1:n) { x[i] ~ dnorm(0, 1) }\n n <- 2 }", (;)),
    "empty loop" => ("model { for (i in 1:0) { x[i] ~ dnorm(0, 1) }\n y ~ dnorm(0, 1) }", (; y=1.0)),
    "data assigned" => ("model { x <- 2\n y ~ dnorm(x, 1) }", (; x=1.0, y=1.0)),
    "data element assigned" => ("model { x[2] <- 2\n y ~ dnorm(x[2], 1) }", (; x=[1.0, 3.0], y=1.0)),
    "wrong number of indices" => ("model { y ~ dnorm(x[1, 1], 1) }", (; x=[1.0, 2.0], y=1.0)),
    "inconsistent number of indices" => ("model { a[1] ~ dnorm(0, 1)\n b ~ dnorm(a[1, 1], 1) }", (;)),
    "float index" => ("model { k <- 4 / 2\n y ~ dnorm(x[k], 1) }", (; x=[1.0, 2.0], y=1.0)),
    "fractional index" => ("model { k <- 3 / 2\n y ~ dnorm(x[k], 1) }", (; x=[1.0, 2.0], y=1.0)),
    "random index" => ("model { k ~ dcat(p[])\n for (j in 1:3) { m[j] ~ dnorm(0, 1) }\n y ~ dnorm(m[k], 1) }", (; p=[0.2, 0.3, 0.5], y=1.0)),
    "random index, two dims" => ("model { k ~ dcat(p[])\n for (j in 1:3) { for (i in 1:2) { m[i, j] ~ dnorm(0, 1) } }\n y ~ dnorm(m[2, k], 1) }", (; p=[0.2, 0.3, 0.5], y=1.0)),
    "loop variable named like data" => ("model { for (x in 1:2) { a[x] ~ dnorm(x, 1) } }", (; x=5)),
    "loop variable named like a random one" => ("model { for (i in 1:2) { a[i] ~ dnorm(i, 1) }\n i ~ dnorm(0, 1) }", (;)),
    "only priors" => ("model { a ~ dnorm(0, 1)\n b <- a + 1\n c ~ dnorm(b, 1)\n d <- c * 2 }", (;)),
    "generated quantities" => ("model { a ~ dnorm(0, 1)\n y ~ dnorm(a, 1)\n p ~ dnorm(a, 1)\n q <- p + 1 }", (; y=1.0)),
    "cycle" => ("model { a ~ dnorm(b, 1)\n b ~ dnorm(a, 1) }", (;)),
    "self reference" => ("model { a[1] ~ dnorm(0, 1)\n for (i in 2:4) { a[i] ~ dnorm(a[i - 1], 1) }\n y ~ dnorm(a[4], 1) }", (; y=1.0)),
    "self reference out of order" => ("model { y ~ dnorm(a[4], 1)\n for (i in 2:4) { a[i] ~ dnorm(a[i - 1], 1) }\n a[1] ~ dnorm(0, 1) }", (; y=1.0)),
    "log of a negative number in data" => ("model { z <- log(d)\n y ~ dnorm(z, 1) }", (; d=-1.0, y=1.0)),
    "log of a negative number in an argument" => ("model { y ~ dnorm(log(d), 1) }", (; d=-1.0, y=1.0)),
    "division by zero in data" => ("model { z <- 1 / d\n y ~ dnorm(z, 1) }", (; d=0, y=1.0)),
    "deep chain, reversed" => ("model { " * join(["a$i <- a$(i-1) + 1" for i in 30:-1:1], "\n") * "\n a0 <- s\n y ~ dnorm(a30, 1) }", (; s=1.0, y=1.0)),
    "computed index of a computed array" => ("model { for (i in 1:3) { r[i] <- a[o[i]] * 2 }\n for (i in 1:3) { o[i] <- 4 - i }\n for (i in 1:3) { a[i] <- d[i] + 1 }\n y ~ dnorm(r[1], 1) }", (; d=[1.0, 2.0, 3.0], y=1.0)),
    "censored" => ("model { a ~ dnorm(0, 1)\n x ~ dnorm(a, 1) C(1, ) }", (;)),
    "truncated" => ("model { a ~ dnorm(0, 1)\n x ~ dnorm(a, 1) T(0, ) }", (; x=1.0)),
    "Int element read by a random node" => ("model { c[1] <- 2\n c[2] ~ dpois(3)\n y ~ dnorm(c[1] + c[2], 1) }", (; y=1.0)),
    "missing scalar data" => ("model { y ~ dnorm(a, 1)\n a ~ dnorm(0, 1) }", (; y=missing)),
    "unused data" => ("model { y ~ dnorm(0, 1) }", (; y=1.0, z=[1, missing], w=3)),
]
GENERATED[] = true
SHARD == 1 && for (name, (text, data)) in edge
    occursin(r"\[[^\]]*:[^\]]*\]\s*<-", text) && (println("SKIP ", name); continue)
    digest("E." * replace(name, " " => "_"), () -> compile(parse_bugs(text), data); verbose=true)
end
println("DONE")
