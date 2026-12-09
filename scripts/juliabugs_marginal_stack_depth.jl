# Smallest task stack each marginalized example needs for a log density, a ForwardDiff
# gradient and latent recovery, and how long each takes once it fits.
using JuliaBUGS, LogDensityProblems, Random, ADTypes, ForwardDiff

const BE = JuliaBUGS.BUGSExamples
const SIZES_MIB = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048)

function smallest_stack(f)
    for mib in SIZES_MIB
        t = Task(f, mib * 2^20)
        schedule(t)
        ok = try
            fetch(t)
            true
        catch err
            overflow = err isa StackOverflowError ||
                (err isa TaskFailedException && t.result isa StackOverflowError)
            overflow || rethrow()
            false
        end
        ok && return mib
    end
    return nothing
end

for key in (:cervix, :eye_tracking)
    ex = only(v[key] for v in values(BE.volumes()) if haskey(v, key))
    model = try
        JuliaBUGS.compile(ex.model_def, ex.data, ex.inits)
    catch
        JuliaBUGS.compile(ex.model_def, ex.data)
    end
    m = JuliaBUGS.set_evaluation_mode(
        JuliaBUGS.settrans(model, true), JuliaBUGS.UseAutoMarginalization()
    )
    g = JuliaBUGS.BUGSModelWithGradient(m, AutoForwardDiff())
    x = JuliaBUGS.getparams(m)
    println("== $key: $(length(m.graph_evaluation_data.sorted_nodes)) nodes, ",
        "$(m.marginalization_cache.n_discrete_finite) discrete")
    checks = (
        "logdensity" => () -> LogDensityProblems.logdensity(m, x),
        "gradient" => () -> LogDensityProblems.logdensity_and_gradient(g, x),
        "recovery" => () -> JuliaBUGS.Model._sample_discrete_latents!!(
            Random.Xoshiro(1), m, m.evaluation_env
        ),
    )
    for (name, f) in checks
        mib = smallest_stack(f)
        if mib === nothing
            println("  $name: overflows even $(last(SIZES_MIB)) MiB")
            continue
        end
        t = Task(() -> (r = f(); s = @elapsed f(); (r, s)), 2 * mib * 2^20)
        schedule(t)
        r, s = fetch(t)
        value = name == "recovery" ? "" : " value $(r isa Tuple ? r[1] : r)"
        println("  $name: needs $mib MiB of stack, $(round(s; digits=3)) s$value")
    end
end
