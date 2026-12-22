using Turing, InferenceObjects, Random

using AbstractMCMC: SamplingOutput

@model function demo(y)
    x ~ Normal()
    y ~ Normal(x, 1)
end;

posterior = sample(Xoshiro(42), demo(0.5), NUTS(), 1000; chain_type=SamplingOutput, progress=false, verbose=false);

prior = sample(Xoshiro(42), demo(0.5), Prior(), 200; chain_type=SamplingOutput, progress=false);

convert_to_inference_data(posterior; prior=prior)

convert_to_inference_data(prior; group=:prior)

idata = convert(InferenceData, posterior);

merge(idata, InferenceData(; prior=convert_to_dataset(prior)))
