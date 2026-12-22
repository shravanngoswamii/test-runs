# Acceptance ratio at the step size `find_good_stepsize` returns, with a target band of 0.25 to 0.75.
using AdvancedHMC, Random, LinearAlgebra, Statistics
const A = AdvancedHMC
gauss(s) = Hamiltonian(UnitEuclideanMetric(length(s)), x -> -sum(abs2, x ./ s) / 2, x -> (-sum(abs2, x ./ s) / 2, -x ./ s .^ 2))
function accept(h, θ, seed; kw...)
    ϵ = find_good_stepsize(MersenneTwister(seed), h, θ; kw...)
    z = A.phasepoint(h, θ, A.rand_momentum(MersenneTwister(seed), h.metric, h.kinetic, θ))
    ϵ, min(1, exp(A.energy(z) - A.A(h, z, ϵ)[2]))
end
println("Julia ", VERSION, " AdvancedHMC ", pkgversion(AdvancedHMC))
println("issue example, seed 1: ", accept(gauss(ones(1)), zeros(1), 1))
inband(a) = 0.25 <= a <= 0.75
for (name, s, θ) in (("1d", ones(1), zeros(1)), ("1d from 1.0", ones(1), ones(1)), ("5d", ones(5), zeros(5)), ("10d mixed scales", 10.0 .^ range(-2, 1; length=10), zeros(10))),
    ϵ0 in (1//10, 1//1000, 50)
    r = [accept(gauss(s), θ, i; initial_step_size=ϵ0) for i in 1:500]
    println(rpad(name, 18), " start=", rpad(ϵ0, 8), " in band ", count(x -> inband(x[2]), r), "/500  median accept ", round(median(last.(r)); digits=3))
end
for n in (3, 5, 10)
    println("seeds 1:$n in band: ", count(i -> inband(accept(gauss(ones(1)), zeros(1), i)[2]), 1:n))
end
h = Hamiltonian(UnitEuclideanMetric(Float32, 2), x -> -sum(abs2, x) / 2, x -> (-sum(abs2, x) / 2, -x))
println("Float32: ", typeof(find_good_stepsize(MersenneTwister(1), h, zeros(Float32, 2))))
