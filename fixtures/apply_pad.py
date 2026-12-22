p = "target/ext/DynamicPPLInferenceObjectsExt.jl"; s = open(p).read()
a = s.index("            if any(ismissing, vals)\n"); b = s.index("            allequal(map(size, vals)) ||")
s = s[:a] + """            if any(ismissing, vals)
                present = first(skipmissing(vals))
                blank = present isa Bool ? false : present isa Real ? NaN : fill(NaN, size(present))
                vals = map(v -> ismissing(v) ? blank : v, vals)
            end
""" + s[b:]
open(p, "w").write(s)
