module RecoveryReviewEyeExample
import JuliaBUGS
using JuliaBUGS: @bugs
using JuliaBUGS.BUGSExamples: Example
include(joinpath(
    dirname(pathof(JuliaBUGS)), "BUGSExamples", "Volume_3", "02_Eye_Tracking.jl"
))
end

using Statistics: median
using JuliaBUGS.Model: UseAutoMarginalization, forward_sample_generated_quantities!!
using JuliaBUGS: settrans, set_evaluation_mode

function review_recovery(label, example, inits, latent)
    model = set_evaluation_mode(
        settrans(compile(example.model_def, example.data, inits), true),
        UseAutoMarginalization(),
    )
    draw(seed) = Base.invokelatest(
        forward_sample_generated_quantities!!, StableRNG(seed), model
    )
    draw(810)
    elapsed = Float64[]
    fingerprints = UInt64[]
    for seed in 811:813
        result = @timed draw(seed)
        push!(elapsed, result.time)
        values = getproperty(result.value, latent)
        push!(
            fingerprints,
            foldl((h, x) -> h * UInt64(0x100000001b3) + UInt64(x), values; init=UInt64(0)),
        )
    end
    println("Recovery ", label, " median_seconds=", median(elapsed), " fingerprints=", fingerprints)
end

eye = RecoveryReviewEyeExample.eye_tracking
review_recovery(
    "Eye Tracking", eye,
    (A=1.0, B=1.0, theta=collect(1.0:10.0), r=fill(0.3, 10)),
    :S,
)
cervix = JuliaBUGS.BUGSExamples.VOLUME_2.cervix
review_recovery("Cervix", cervix, cervix.inits_alternative, :x)
