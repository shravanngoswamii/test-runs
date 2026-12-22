# AbstractMCMC's `chain_type=Vector{T}` on base and head.
using Turing, Random, DynamicPPL
function report(tag, f)
    try
        println(tag, " => ", f())
    catch e
        println(tag, " => ERROR ", first(replace(sprint(showerror, e), '\n' => ' '), 200))
    end
end
@model demo() = x ~ Normal()
for ct in (Vector{Any}, Vector{DynamicPPL.ParamsWithStats}, Any)
    report("$ct/1", () -> (c = sample(Xoshiro(1), demo(), MH(), 5; chain_type=ct, progress=false); (typeof(c), size(c))))
    report("$ct/2", () -> (c = sample(Xoshiro(1), demo(), MH(), MCMCSerial(), 5, 2; chain_type=ct, progress=false); (typeof(c), size(c))))
end
println("DONE")
