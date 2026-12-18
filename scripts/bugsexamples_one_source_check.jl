# Does each example's hand-written `@bugs` block equal its BUGS text, parsed?
using JuliaBUGS
using JuliaBUGS: BUGSExamples, Parser
using MacroTools: MacroTools

strip(ex) = MacroTools.striplines(MacroTools.unblock(ex))
norm(ex) = MacroTools.postwalk(x -> x isa Expr && x.head == :block ? strip(x) : x, strip(ex))

function difflines(a, b)
    la, lb = split(string(a), '\n'), split(string(b), '\n')
    out = String[]
    for i in 1:max(length(la), length(lb))
        x, y = get(la, i, ""), get(lb, i, "")
        x == y || push!(out, "    hand: $(x)\n    text: $(y)")
        length(out) >= 6 && break
    end
    return out
end

same = String[]
for (vname, vol) in ((:vol_1, BUGSExamples.VOLUME_1), (:vol_2, BUGSExamples.VOLUME_2))
    for (key, ex) in pairs(vol)
        hand = norm(ex.model_def)
        results = map(((true, false), (true, true), (false, false))) do (rp, ne)
            try
                parsed = norm(Parser._bugs_string_input(ex.original_syntax_program, rp, ne))
                (rp, ne, parsed == hand, parsed)
            catch e
                (rp, ne, false, first(split(sprint(showerror, e), '\n')))
            end
        end
        hit = findfirst(r -> r[3], results)
        if hit !== nothing
            push!(same, string(key))
            println("SAME  $vname.$key  replace_period=$(results[hit][1]) no_enclosure=$(results[hit][2])")
        else
            println("DIFF  $vname.$key")
            for (rp, ne, _, parsed) in results
                if parsed isa AbstractString
                    println("  replace_period=$rp no_enclosure=$ne: throws $parsed")
                elseif rp
                    println("  replace_period=$rp no_enclosure=$ne:")
                    foreach(println, difflines(hand, parsed))
                end
            end
        end
    end
end
println("same: ", length(same))
