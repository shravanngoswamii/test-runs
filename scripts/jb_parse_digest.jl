# How each version parses BUGS text: bundled programs, random programs and edge cases.
using JuliaBUGS, StableRNGs, SHA, Random
h(s) = bytes2hex(sha256(s))[1:12]
short(e) = replace(first(sprint(showerror, e), 260), "\n" => " / ")
parse_it(s, args...) = try string(JuliaBUGS.Parser._bugs_string_input(s, args...)) catch e; "ERR " * string(nameof(typeof(e))) * ": " * short(e) end
one_line(s) = replace(s, r"\s*\n\s*" => " ; ")

root = joinpath(pkgdir(JuliaBUGS), "src", "BUGSExamples")
programs = Pair{String,String}[]
for (dir, _, files) in walkdir(root), f in sort(files)
    endswith(f, ".jl") || continue
    text = read(joinpath(dir, f), String)
    for (n, m) in enumerate(eachmatch(r"\"\"\"(.*?)\"\"\""s, text))
        occursin("model", m[1]) && push!(programs, "$f#$n" => String(m[1]))
    end
end
for (name, p) in programs, keep in (true, false)
    r = parse_it(p, keep)
    println("DIG P.$name.$keep ", startswith(r, "ERR") ? r : h(r))
end

# Random right-hand sides with random spacing, comments and line breaks.
function gap(r)
    c = rand(r, 1:12)
    c <= 6 ? "" : c <= 10 ? " " : c == 11 ? "\n  " : " # note\n "
end
function ex(r, d)
    c = d == 0 ? rand(r, 1:4) : rand(r, 1:10)
    c == 1 && return pick(r, ["1", "2.5", "1.0E-3", "0", "3"])
    c == 2 && return pick(r, ["a", "b.c", "tau", "x_y"])
    c == 3 && return "v[" * pick(r, ["i", "i+1", "i -1", "1:N", "", "k[i]"]) * "]"
    c == 4 && return "M[" * pick(r, ["i,", ",2", "1:2 , 3", "i, 1 : K"]) * "]"
    c == 5 && return "(" * gap(r) * ex(r, d - 1) * gap(r) * ")"
    c == 6 && return pick(r, ["exp", "step", "log"]) * "(" * ex(r, d - 1) * gap(r) * ")"
    c == 7 && return "max(" * ex(r, d - 1) * gap(r) * "," * gap(r) * ex(r, d - 1) * ")"
    c == 8 && return "-" * ex(r, d - 1)
    return ex(r, d - 1) * gap(r) * pick(r, ["+", "-", "*", "/", "^"]) * gap(r) * ex(r, d - 1)
end
pick(r, v) = v[rand(r, 1:length(v))]
for seed in 1:3000
    r = StableRNG(seed)
    arrow = pick(r, ["<-", " <- ", "<- "])
    s = "model { x$(arrow)$(ex(r, 3)) }"
    println("DIG X$seed ", h(s), " ", one_line(s), " => ", one_line(parse_it(s)))
end

edge = ["x<--1", "x<-1", "x <- -1", "x<---1", "x <- 2^-1", "x <- -2^2", "x <- 2^3^2", "x <- a - -b", "x <- a--b", "x <- a+-b", "x <- a/b/c", "x <- a/b*c",
    "x <- 1.", "x <- .5", "x <- 1.E-3", "x <- 1.0e+3", "x <- 1.*a", "x <- 2.0*a", "x <- 1e400", "x <- 100000000000000000000",
    "x[i]<-1", "x[1 : N] <- y[ ]", "x[,1] <- y[,]", "x[i,] ~ dmnorm(m[], P[,])", "x <- a[i][j]", "x <- a[1:2:3]", "x <- a[-1]", "x <- a[i+1:N]", "x <- a[(i+1):N]",
    "logit(p) <- a + b", "logit(p[i]) <- a", "log(m) <- -a", "cloglog(p) <- a", "probit(p) <- a", "foo(p) <- a", "logit(p) ~ dnorm(0, 1)", "logit(p) = a",
    "x ~ dnorm(0, 1) T(0, )", "x ~ dnorm(0, 1)T(,1)", "x ~ dnorm(0, 1) C(0, 1)", "x ~ dnorm(0, 1) I(0, )", "x ~ dnorm(0, 1) T(,)", "x ~ dnorm(0, 1)\n T(0, 1)", "x ~ dnorm(0, 1) T(0)",
    "x ~ dnorm(0, 1)\n T ~ dnorm(0, 1)", "x ~ dnorm(0, 1) T <- 2", "x ~ dnorm(0, 1)\n C[1] <- 2", "x ~ dnorm(0, 1); T(0, 1)",
    "x <- 1 y <- 2", "x <- 1; y <- 2;", "x <- 1;; y <- 2", "x <- a y ~ dnorm(0, 1)", "x <- 1, y <- 2",
    "for (i in 1:N) { x[i] <- i }", "for(i in 1:N){x[i]<-i}", "for (i in 1:N) { x[i] <- i };", "for (i in 1 : N + 1) { x[i] <- i }", "for (i in (n+1) : (n+m)) { x[i] <- i }", "for (i in 1:N) x[i] <- i", "for (i in 1:N) { }", "for (i.j in 1:N) { x[i.j] <- 1 }",
    "a.b <- 1\n y <- a.b", "a.b <- 1\n a_b <- 2", "a_b <- 1\n y <- a_b", "a..b <- 1", "a.b.c <- 1", ".a <- 1", "a. <- 1", "beta.1 <- 1", "beta1.2 <- 1", "x.new[i] <- 1", "pop.mean <- exp(b.i)",
    "end <- 1", "true[1] <- 2", "x <- true[1]", "function <- 1", "let <- 2\n x <- let", "in <- 2", "model <- 2", "global.x <- 1", "x <- end.a",
    "x <- step(a)", "x <- step(a - b) + step.x", "x <- equals(a, 1)", "x <- f (a)", "x <- dnorm(0, 1)", "x ~ a", "x ~ 1", "x ~ dnorm(0, 1) + 1", "x ~ dflat()",
    "x <- inprod(a[], b[])", "x <- a %*% b", "x <- a > b", "x <- a == b", "x <- \"s\"", "x <- 'a'", "x <- a\$b", "x <- a!b", "x <- !a", "x <- a\\b", "x <- @a", "x <- a?b:c", "x <- [1, 2]", "x <- c(1, 2)",
    "x = 1", "x := 1", "x -> y", "1 -> x", "x <- y <- 2", "x == 1", "x < 1",
    "x <- 1 # note", "x <- 1 # it's a \"note\"", "#====== part =====\n x <- 1", "#= part\n x <- 1", "x <- 1 #=\n y <- 2", "# a =# b\n x <- 1", "x <- a +\n b", "x <- a\n + b", "x <- a\n - b", "x <- a\n -b\n y <- 1",
    "x <- 2a", "x <- 2(a)", "x <- (a)(b)", "x <- a(b)(c)", "x <- a'", "x <- 0x10", "x <- 1f0", "x <- 1_000", "x <- 0b11", "x <- NaN", "x <- Inf", "x <- pi", "x <- α + β", "x <- a₁", "x <- a . b", "x <- a.\nb", "x <- 5 - 3", "x <- 5 -3", "x <- 5-3", "x <- f(5 -3)", "x <- f(a -b, c)", "x <- a[5 -3]", "x <- -(-1)", "x <- +1", "x <- + a",
    ""]
for s in edge
    println("DIG E ", repr(s), " => ", one_line(parse_it("model {\n $s \n}")))
end
for (s, args) in [("x <- 1", (true, true)), ("x <- 1 }", (true, true)), ("x <- 1 # end", (true, true)), ("a.b <- 1\n a_b <- 2", (false, true)), ("model { x <- 1 } y <- 2", ()), ("model { x <- 1 } ;", ()), ("model\n{\n x <- 1\n}\n", ()),
    ("# top\nmodel { x <- 1 }", ()), ("model { x <- 1 } # end", ()), ("model{x<-1}", ()), ("Model { x <- 1 }", ()), ("model { x <- 1", ()), ("var x[3]; model { x[1] <- 1 }", ()), ("data { y <- 1 } model { x <- y }", ()), ("model { x <- 1 }\nlist(a = 1)", ()), ("", ()), ("model {}", ()), ("model { # c\n }", ()), ("x <- 1\r\ny <- 2\r\n", (true, true)), ("model {\r\n x <- 1\r\n y <- x\r\n}", ())]
    println("DIG T ", repr(s), " ", args, " => ", one_line(parse_it(s, args...)))
end
function parse_all(programs)
    for (_, p) in programs
        try
            JuliaBUGS.Parser._bugs_string_input(p)
        catch
        end
    end
end
t = [(@elapsed parse_all(programs)) for _ in 1:10]
println("TIME all ", length(programs), " programs, median of the last nine: ", round(1000 * sort(t[2:end])[5]; digits=1), " ms, first ", round(1000 * t[1]; digits=0),
    " ms, allocated ", round((@allocated parse_all(programs)) / 2^20; digits=1), " MiB")
println("DONE")
