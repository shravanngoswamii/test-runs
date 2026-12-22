using Turing, InferenceObjects, Random

using AbstractMCMC: SamplingOutput

@model function demo(y)
    x ~ Normal()
    y ~ Normal(x, 1)
end;

output = sample(Xoshiro(42), demo(0.5), HMC(0.5, 10), 5; chain_type=SamplingOutput, progress=false);

idata = convert(InferenceData, output);

vec(idata.sample_stats.diverging)

Array(idata.sample_stats.diverging)

sum(idata.sample_stats.diverging)

[draw.stats for draw in output.samples[1:2, 1]]

nuts = sample(Xoshiro(42), demo(0.5), NUTS(), 5; chain_type=SamplingOutput, progress=false, verbose=false);

Array(convert(InferenceData, nuts).sample_stats.diverging)

warm = sample(Xoshiro(42), demo(0.5), NUTS(), 5; discard_adapt=false, chain_type=SamplingOutput, progress=false, verbose=false);

Array(convert(InferenceData, warm).sample_stats.diverging)

using SliceSampling

output = sample(Xoshiro(42), demo(0.5), externalsampler(RandPermGibbs(SliceSteppingOut(2.0))), 5; chain_type=SamplingOutput, progress=false);

convert(InferenceData, output)

[draw.stats for draw in output.samples[1:2, 1]]
