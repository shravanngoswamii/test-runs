# Enzyme on models conditioned at a slice, which reach `VarNamedTuples._overlaps`.
using DynamicPPL, ADTypes, DifferentiationInterface, Distributions, Enzyme, ForwardDiff
using LinearAlgebra, StableRNGs
using DynamicPPL.TestUtils.AD: run_ad

@model function slice()
    x = zeros(2, 2)
    x[:, 1] ~ MvNormal(zeros(2), I)
    m ~ Normal(x[1, 1], 1)
    return nothing
end

nested = only(m for m in DynamicPPL.TestUtils.DEMO_MODELS if string(m.f) == "demo_nested_colons")
modes = (;
    forward=AutoEnzyme(; mode=set_runtime_activity(Forward)),
    reverse=AutoEnzyme(; mode=set_runtime_activity(Reverse)),
)
for (name, model) in (("slice", slice()), ("demo_nested_colons", nested))
    values = rand(StableRNG(1), model)
    given = filter(vn -> DynamicPPL.getsym(vn) != :m, keys(values))
    conditioned = condition(model, DynamicPPL.subset(values, Tuple(given)))
    for (mode, adtype) in pairs(modes)
        result = try
            run_ad(conditioned, adtype; rng=StableRNG(468), test=true, benchmark=false)
            "gradient matches ForwardDiff"
        catch e
            string(nameof(typeof(e)), ": ", first(replace(sprint(showerror, e), r"\s+" => " "), 420))
        end
        println("RESULT ", name, " ", mode, ": ", result)
    end
end
