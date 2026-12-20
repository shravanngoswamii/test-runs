using AdvancedHMC
using ForwardDiff
using Random
using Statistics
using Distributions: logpdf, InverseGamma, Normal

const AH = AdvancedHMC
println("AdvancedHMC ", pkgversion(AdvancedHMC))

function hamiltonian(ℓπ, D)
    ∂ℓπ∂θ(θ) = (ℓπ(θ), ForwardDiff.gradient(ℓπ, θ))
    return Hamiltonian(DiagEuclideanMetric(D), ℓπ, ∂ℓπ∂θ)
end

# Acceptance probability of one leapfrog step of size ϵ from the momentum the search draws.
function accept_prob(seed, h, θ, ϵ)
    r = AH.rand_momentum(MersenneTwister(seed), h.metric, h.kinetic, θ)
    z = AH.phasepoint(h, θ, r)
    _, H′ = AH.A(h, z, ϵ)
    return min(1, exp(AH.energy(z) - H′))
end

gdemo(θ) = begin
    s = exp(θ[1])
    m = θ[2]
    logpdf(InverseGamma(2, 3), s) + θ[1] + logpdf(Normal(0, sqrt(s)), m) +
    logpdf(Normal(m, sqrt(s)), 1.5) + logpdf(Normal(m, sqrt(s)), 2.0)
end
σs = 10 .^ range(-2, 2; length=10)
targets = [
    ("normal 1-d", θ -> -sum(abs2, θ) / 2, 1),
    ("normal 10-d", θ -> -sum(abs2, θ) / 2, 10),
    ("normal 100-d", θ -> -sum(abs2, θ) / 2, 100),
    ("scaled normal 10-d", θ -> -sum(abs2, θ ./ σs) / 2, 10),
    ("gdemo", gdemo, 2),
]

println("\n## Issue example: 1-d standard normal from zero, MersenneTwister(1)")
h1 = hamiltonian(θ -> -sum(abs2, θ) / 2, 1)
ϵ = find_good_stepsize(MersenneTwister(1), h1, zeros(1))
println("ϵ = ", round(ϵ; digits=6), "  α = ", round(accept_prob(1, h1, zeros(1), ϵ); digits=6))

println("\n## Returned step size against the 0.25 to 0.75 band, seeds 1:200")
for (name, ℓπ, D) in targets
    h = hamiltonian(ℓπ, D)
    αs = Float64[]
    ϵs = Float64[]
    for seed in 1:200
        θ = randn(Xoshiro(10_000 + seed), D) .* (name == "scaled normal 10-d" ? σs : 1)
        ϵ = find_good_stepsize(MersenneTwister(seed), h, θ)
        push!(ϵs, ϵ)
        push!(αs, accept_prob(seed, h, θ, ϵ))
    end
    inband = count(a -> 0.25 <= a <= 0.75, αs)
    println(rpad(name, 20), " in band ", lpad(inband, 3), "/200  below ", lpad(count(<(0.25), αs), 3),
        "  above ", lpad(count(>(0.75), αs), 3), "  median ϵ ", round(median(ϵs); sigdigits=4),
        "  median α ", round(median(αs); digits=4))
end

println("\n## NUTS after the default search, seeds 1:10")
for (name, ℓπ, D, truth) in (("gdemo", gdemo, 2, nothing), ("normal 10-d", θ -> -sum(abs2, θ) / 2, 10, zeros(10)))
    errs = Float64[]
    accs = Float64[]
    finals = Float64[]
    inits = Float64[]
    for seed in 1:10
        rng = Xoshiro(seed)
        h = hamiltonian(ℓπ, D)
        θ0 = randn(rng, D)
        ϵ0 = find_good_stepsize(rng, h, θ0)
        integrator = Leapfrog(ϵ0)
        kernel = HMCKernel(Trajectory{MultinomialTS}(integrator, GeneralisedNoUTurn()))
        adaptor = StanHMCAdaptor(MassMatrixAdaptor(h.metric), StepSizeAdaptor(0.8, integrator))
        samples, stats = sample(rng, h, kernel, θ0, 3000, adaptor, 1000; progress=false, verbose=false)
        post = samples[1001:end]
        est = name == "gdemo" ? mean(θ -> [exp(θ[1]), θ[2]], post) : mean(post)
        ref = name == "gdemo" ? [49 / 24, 7 / 6] : truth
        push!(errs, maximum(abs.(est .- ref)))
        push!(accs, mean(s -> s.acceptance_rate, stats[1001:end]))
        push!(finals, stats[end].step_size)
        push!(inits, ϵ0)
    end
    println(rpad(name, 12), " initial ϵ ", round.(inits; sigdigits=3))
    println(rpad(name, 12), " final ϵ   ", round.(finals; sigdigits=3))
    println(rpad(name, 12), " mean acceptance ", round.(accs; digits=3))
    println(rpad(name, 12), " max |mean error| ", round.(errs; digits=3))
end
