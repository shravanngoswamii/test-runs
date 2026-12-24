# Run each Volume 1 docs page's code and compare its models and data with BUGSExamples.
using JuliaBUGS

const EX = JuliaBUGS.BUGSExamples.VOLUME_1
const DIR = joinpath("jb", "JuliaBUGS", "docs", "src", "examples")

pagekeys(page) = [k for k in keys(EX) if String(k) == page || startswith(String(k), page * "_")]

function sameentries(a::NamedTuple, b::NamedTuple)
    Set(keys(a)) == Set(keys(b)) || return false
    return all(isequal(a[k], b[k]) for k in keys(a))
end

for file in sort(readdir(DIR))
    file == "index.md" && continue
    page = first(splitext(file))
    text = read(joinpath(DIR, file), String)
    blocks = [m.captures[1] for m in eachmatch(r"```@example \w+\n(.*?)```"s, text)]
    mod = Module(Symbol("page_", page))
    Core.eval(mod, :(using JuliaBUGS))
    for block in blocks
        try
            Base.invokelatest(include_string, mod, block)
        catch e
            println(page, ": block error: ", first(sprint(showerror, e), 300))
        end
    end
    ks = pagekeys(page)
    vars = [n for n in names(mod; all=true) if isdefined(mod, n)]
    defs = [(n, getfield(mod, n)) for n in vars if getfield(mod, n) isa JuliaBUGS.BUGSModelDef]
    println("== ", page, " keys=", ks, " defs=", first.(defs))
    for (n, d) in defs
        hits = [k for k in ks if d.model_def == EX[k].model_def]
        if isempty(hits)
            println("  model ", n, ": NO MATCH")
            for k in ks
                println("  --- page ", n)
                show(stdout, MIME"text/plain"(), d)
                println()
                println("  --- package ", k)
                show(stdout, MIME"text/plain"(), JuliaBUGS.BUGSModelDef(EX[k].model_def))
                println()
            end
        else
            println("  model ", n, ": matches ", hits)
        end
    end
    if isdefined(mod, :data)
        data = getfield(mod, :data)
        for k in ks
            ok = data isa NamedTuple && sameentries(data, EX[k].data)
            println("  data vs ", k, ": ", ok ? "same" : "DIFFERENT")
            if !ok && data isa NamedTuple
                a, b = data, EX[k].data
                println("    only page: ", setdiff(keys(a), keys(b)), " only package: ", setdiff(keys(b), keys(a)))
                for f in intersect(keys(a), keys(b))
                    isequal(a[f], b[f]) || println("    differs: ", f)
                end
            end
        end
    else
        println("  no `data` variable")
    end
    for k in ks
        println("  reference_results ", k, ": ", EX[k].reference_results === nothing ? "nothing" : keys(EX[k].reference_results))
    end
end
