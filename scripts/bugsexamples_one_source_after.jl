# After the change: every example still loads, compiles where it did, and Ice parses `exp`.
using JuliaBUGS
using JuliaBUGS: BUGSExamples
for (vname, vol) in ((:vol_1, BUGSExamples.vol_1), (:vol_2, BUGSExamples.vol_2))
    for (key, ex) in pairs(vol)
        r = try
            compile(ex.model_def, ex.data, ex.inits); "compiles"
        catch e
            "throws " * first(split(sprint(showerror, e), '\n'))
        end
        println(vname, ".", key, " hash=", string(hash(string(ex.model_def)); base=16), " ", r)
    end
end
ice = BUGSExamples.ice
println("ice has expr: ", occursin("expr(", string(ice.model_def)), " exp: ", occursin("exp(", string(ice.model_def)))
println("ice ", try compile(ice.model_def, ice.data, ice.inits); "compiles" catch e; "throws " * first(split(sprint(showerror, e), '\n')) end)
