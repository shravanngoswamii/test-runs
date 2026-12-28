# Which bundled examples start from their published initial values, for each AD backend and evaluation mode?
using JuliaBUGS, ADTypes, ChainRules, DifferentiationInterface, ForwardDiff, LogDensityProblems, Logging, Mooncake, Random, ReverseDiff
using JuliaBUGS: UseAutoMarginalization, UseGeneratedLogDensityFunction, UseGraph, set_evaluation_mode
using JuliaBUGS.Model: BUGSModelWithGradient, find_initial_params
import AdvancedHMC
global_logger(NullLogger())

const EXAMPLES = collect(pairs(merge(JuliaBUGS.BUGSExamples.VOLUME_1, JuliaBUGS.BUGSExamples.VOLUME_2)))
const DISCRETE = (:eyes, :cervix, :biopsies, :hearts)
short(e) = replace(first(sprint(showerror, e), 110), '\n' => ' ')

for (i, (name, ex)) in enumerate(EXAMPLES)
    mod1(i, 6) == PART || continue
    modes = name in DISCRETE ? (UseGraph(), UseAutoMarginalization()) : (UseGraph(),)
    for mode in modes, adtype in (AutoForwardDiff(), AutoReverseDiff(; compile=false), AutoMooncake(; config=nothing))
        Random.seed!(1)
        t = @elapsed result = try
            model = set_evaluation_mode(compile(ex.model_def, ex.data, ex.inits), mode)
            find_initial_params(Xoshiro(1), BUGSModelWithGradient(model, adtype))
            "starts"
        catch e
            e isa ArgumentError && occursin("adtype", e.msg) ? "no start, suggests another adtype" : "no start: " * short(e)
        end
        println("RESULT ", rpad(name, 26), rpad(nameof(typeof(mode)), 24), rpad(nameof(typeof(adtype)), 17), result, "  (", round(t; digits=1), " s)")
    end
end
