using MCMCChains, Random

println("Julia ", VERSION, ", MCMCChains ", pkgversion(MCMCChains))

function message(f)
    try
        f()
        return "no error"
    catch e
        return first(sprint(showerror, e), 300)
    end
end
show_case(label, f) = println(rpad(label, 34), message(f))

chn = Chains(rand(10, 2, 1), ["x", "y[1]"])
longer = Chains(rand(10, 3, 1), ["x", "y[1]", "y[2]"])
reordered = Chains(rand(10, 2, 1), ["y[1]", "x"])
other = Chains(rand(10, 2, 1), ["x", "z"])
many = Chains(rand(10, 22, 1), ["x"; ["y[$i]" for i in 1:21]])
eleven = Chains(rand(10, 12, 1), ["x"; "y[1]"; ["w[$i]" for i in 1:10]])
ten = Chains(rand(10, 11, 1), ["x"; "y[1]"; ["w[$i]" for i in 1:9]])

show_case("chainscat(chn, longer)", () -> chainscat(chn, longer))
show_case("chainscat(longer, chn)", () -> chainscat(longer, chn))
show_case("chainsstack([chn, chn, longer])", () -> chainsstack([chn, chn, longer]))
show_case("vcat(chn, longer)", () -> vcat(chn, setrange(longer, 11:20)))
show_case("hcat(chn, longer)", () -> hcat(chn, longer))
show_case("chainscat(chn, reordered)", () -> chainscat(chn, reordered))
show_case("chainscat(chn, other)", () -> chainscat(chn, other))
show_case("chainscat(chn, many)", () -> chainscat(chn, many))
show_case("chainscat(chn, eleven)", () -> chainscat(chn, eleven))
show_case("chainscat(chn, ten)", () -> chainscat(chn, ten))
show_case("chainscat(chn, chn)", () -> size(chainscat(chn, chn)))
show_case("vcat(chn, chn)", () -> size(vcat(chn, setrange(chn, 11:20))))
show_case("ranges differ", () -> chainscat(chn, setrange(chn, 11:20)))
