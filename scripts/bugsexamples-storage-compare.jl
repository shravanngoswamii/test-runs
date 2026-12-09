# Compares JuliaBUGS main's hand-written BUGSExamples with the file-backed ones on the checked-out branch.
using JuliaBUGS, MacroTools

const MAIN = "d26cfcb8"
old_dir = mktempdir()
run(`git clone -q https://github.com/TuringLang/JuliaBUGS.jl $old_dir/repo`)
run(`git -C $old_dir/repo checkout -q $MAIN`)

module Old end
Base.include(Old, joinpath(old_dir, "repo/JuliaBUGS/src/BUGSExamples/BUGSExamples.jl"))
const O = Old.BUGSExamples
const N = JuliaBUGS.BUGSExamples

same(a, b) = isequal(a, b) && typeof(a) == typeof(b)
same(a::NamedTuple, b::NamedTuple) =
    keys(a) == keys(b) && all(same(a[k], b[k]) for k in keys(a))
same(a::Expr, b::Expr) = MacroTools.striplines(a) == MacroTools.striplines(b)

function compare(label, old, new)
    diffs = String[]
    for f in fieldnames(typeof(old))
        a, b = getfield(old, f), getfield(new, f)
        if f === :original_syntax_program
            strip(a) == strip(b) || push!(diffs, "original_syntax_program (text)")
        elseif !same(a, b)
            detail = a isa NamedTuple && b isa NamedTuple ?
                     " keys old=$(keys(a)) new=$(keys(b)) differing=$(filter(k -> k in keys(b) && !same(a[k], b[k]), collect(keys(a))))" :
                     " old=$(typeof(a)) new=$(typeof(b))"
            push!(diffs, string(f, detail))
        end
    end
    println(rpad(label, 34), isempty(diffs) ? "identical" : join(diffs, "\n" * " "^34))
end

@assert N.vol_1 === N.VOLUME_1 && N.vol_2 === N.VOLUME_2
println("vol_1 keys equal: ", keys(O.vol_1) == keys(N.vol_1))
println("vol_2 keeps every old key: ", issubset(keys(O.vol_2), keys(N.vol_2)), " new only: ", setdiff(keys(N.vol_2), keys(O.vol_2)))
for vol in (:vol_1, :vol_2), (k, old) in pairs(getfield(O, vol))
    compare("$vol.$k", old, getfield(getfield(N, vol), k))
end
compare("ice", O.ice, N.ice)
for vol in (:vol_1, :vol_2), (k, ex) in pairs(getfield(N, vol))
    compile(ex.model_def, ex.data, ex.inits) isa JuliaBUGS.BUGSModel || println("does not compile: $k")
end
println("done")
