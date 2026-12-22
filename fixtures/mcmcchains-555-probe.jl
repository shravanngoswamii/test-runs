using MCMCChains, Statistics, Random, DataFrames, JSON
using MCMCChains: chainscat, chainsstack
println("Julia ", VERSION, ", MCMCChains ", pkgversion(MCMCChains))
function t(f, label)
    r = try
        string("ok  ", first(replace(repr(f(); context = :limit => true), "\n" => " "), 260))
    catch e
        string("ERR ", first(replace(sprint(showerror, e), "\n" => " "), 200))
    end
    println(rpad(label, 44), r)
end
Random.seed!(1)
a = Chains(rand(100, 2, 1), ["x", "y[1]"])
b = Chains(rand(100, 3, 1), ["x", "y[1]", "y[2]"])
t(() -> names(chainscat(a, b)), "PR body example")
t(() -> isequal(chainscat(a, b).value.data, cat(hcat(a.value.data, fill(missing, 100, 1, 1)), b.value.data; dims = 3)), "values")
t(() -> names(chainsstack([a, b, a])), "chainsstack of three")
t(() -> names(chainscat(b, a)), "wider chain first")
p = Chains(b.value.data[:, [3, 1, 2], :], ["y[2]", "x", "y[1]"])
t(() -> chainscat(b, p).value.data == cat(b.value.data, b.value.data; dims = 3), "same names, other order")
t(() -> eltype(chainscat(b, p).value.data), "same names, other order: eltype")
t(() -> typeof(chainscat(b, b)) == typeof(b), "same names: type unchanged")
t(() -> vcat(a, setrange(b, 101:200)).value.data[[1, 101], 3, 1], "vcat")
t(() -> eltype(chainscat(Chains(rand(1:3, 100, 1, 1), ["k"]), a).value.data), "Int and Float64")
t(() -> chainscat(a, Chains(rand(99, 3, 1))), "ranges still checked")
t(() -> vcat(a, Chains(rand(5, 3, 2); start = 101)), "chain count still checked")
# section that only exists in the second chain and brings no new name
s1 = Chains(rand(100, 2, 1), ["x", "lp"], (parameters = ["x"], internals = ["lp"]))
s2 = Chains(rand(100, 3, 1), ["x", "lp", "z"], (parameters = ["x", "z"], stats = ["lp"]))
t(() -> chainscat(s1, s2).name_map, "lp in another section")
t(() -> chainscat(s1, Chains(s2.value.data[:, 1:2, :], ["x", "lp"], (parameters = ["x"], stats = ["lp"]))).name_map, "lp in another section, no new name")
t(() -> sprint(show, MIME"text/plain"(), chainscat(s1, s2)) |> length, "show with empty section")
before = deepcopy(s1.name_map); try; chainscat(s1, s2); catch; end
t(() -> s1.name_map == before, "input name_map untouched")

HEAD = pkgversion(MCMCChains) >= v"8.3"
for (label, c) in (!HEAD ? () : ("joined" => chainscat(a, b), "vcat joined" => vcat(a, setrange(b, 101:200))))
    println("--- ", label)
    t(() -> length(sprint(show, MIME"text/plain"(), c)), "show")
    for f in (summarystats, quantile, mean, var, std, ess, rhat, ess_rhat, mcse, hpd, cor, cov, autocor, gelmandiag, gewekediag, heideldiag, rafterydiag, MCMCChains.changerate, describe)
        t(() -> (r = f === describe ? sprint(describe, c) |> length : f(c); r isa ChainDataFrame ? r.nt : r isa Number ? r : typeof(r).name.name), string(f))
    end
    for f in (summarystats, quantile, mean, hpd)
        t(() -> [r.nt for r in f(c; append_chains = false)], "$f append_chains=false")
    end
    t(() -> size(DataFrame(c)), "DataFrame")
    t(() -> size(Array(c)), "Array")
    t(() -> eltype(get(c, Symbol("y[2]"))[1]), "get")
end
println("--- control: a hand-made chain with an all-missing column in one chain, no joining")
h = Chains(cat(hcat(a.value.data, fill(missing, 100, 1, 1)), b.value.data; dims = 3), ["x", "y[1]", "y[2]"])
t(() -> quantile(h; append_chains = false)[1].nt, "quantile append_chains=false")
t(() -> gewekediag(h) |> length, "gewekediag")
t(() -> hpd(h).nt, "hpd")
t(() -> summarystats(h).nt, "summarystats")
HEAD || exit()
big = Chains(rand(100, 3000, 1)); big2 = Chains(rand(100, 3001, 1))
chainscat(big, big2)
println("join 3000 names: ", @elapsed(redirect_stderr(() -> chainscat(big, big2), devnull)), " s")
println("same 3000 names: ", @elapsed(chainscat(big, big)), " s")
