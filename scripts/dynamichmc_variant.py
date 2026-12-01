from pathlib import Path
import sys

phase = sys.argv[1]
source = Path("extension-base.jl" if phase in ("base", "first-draw-only") else "extension-head.jl").read_text()
if phase in ("first-draw-only", "warmup-only"):
    old = "steps = DynamicHMC.mcmc_steps(results.sampling_logdensity, results.final_warmup_state)"
    assert source.count(old) == 1
    algorithm = "spl.sampler" if phase == "first-draw-only" else "DynamicHMC.NUTS()"
    source = source.replace(old, f"""steps = DynamicHMC.mcmc_steps(
        rng, {algorithm}, results.final_warmup_state.κ, ldf, results.final_warmup_state.ϵ
    )""")
Path("target/ext/TuringDynamicHMCExt.jl").write_text(source)
