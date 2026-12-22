import subprocess, sys
shard, shards = int(sys.argv[1]), int(sys.argv[2])
p = "target/ext/DynamicPPLInferenceObjectsExt.jl"; src = open(p).read()
M = {
 "none": ("", ""),
 "no-iterations-check": ("value.iterations == output.iterations && size(value)", "size(value)"),
 "no-size-check": ("value.iterations == output.iterations && size(value) == size(output)", "value.iterations == output.iterations"),
 "stats-unchecked": ("=> _checked(k, v) for", "=> v for"),
 "params-unchecked": ("Symbol(name) => _checked(name, value)", "Symbol(name) => value"),
 "no-group-check": ("group === :posterior ||", "true ||"),
 "no-densify": ("_variables(densify!!(_sampling_output_params(draw)))", "_variables(_sampling_output_params(draw))"),
 "no-collision-check": ("allunique(map(first, stats)) || throw(", "true || throw("),
 "no-shape-check": ("allequal(map(size, vals)) ||", "true ||"),
 "no-draw-coord": ("coords=(; draw=output.iterations, pairs(coords)...)", "coords=(; pairs(coords)...)"),
 "user-attrs-lose": ("        attrs = merge(\n            Dict{String,Any}(\n                \"start_time\" => [t.start for t in times],\n                \"stop_time\" => [t.stop for t in times],\n            ),\n            attrs,\n        )", "        attrs = merge(attrs, Dict{String,Any}(\"start_time\" => [t.start for t in times], \"stop_time\" => [t.stop for t in times]))"),
 "no-energy-name": ("    :hamiltonian_energy => :energy,\n", ""),
 "pad-array-stat": ("all(v -> v isa Union{Missing,Real}, vals) || throw(", "true || throw("),
 "stats-in-other-groups": ("return _stack(map(_params, value.samples))", "return merge(_stack(map(_params, value.samples)), _stack(map(_stats, value.samples); pad=true))"),
}
for i, (name, (a, b)) in enumerate(M.items()):
    if name != "none" and i % shards != shard: continue
    assert name == "none" or src.count(a) == 1, name
    open(p, "w").write(src if name == "none" else src.replace(a, b))
    r = subprocess.run(["julia", "--project=env", "target/test/ext/DynamicPPLInferenceObjectsExt.jl"], capture_output=True, text=True)
    out = r.stdout + r.stderr
    line = next((l for l in out.splitlines() if l.startswith("DynamicPPLInferenceObjectsExt")), out.strip().splitlines()[-1] if out.strip() else "")
    print(f"{name:26}{'PASSES' if r.returncode == 0 else 'caught'}  {line}", flush=True)
open(p, "w").write(src)
