using Pkg

benchmark = raw"""
using Mooncake, Chairmarks, Random

pow_scalar(z) = z[1]^z[2]
pow_sum(z) = sum(z[i]^z[end] for i in 1:(length(z) - 1))

function bench(f, z)
    cache = Mooncake.prepare_gradient_cache(f, z)
    Mooncake.value_and_gradient!!(cache, f, z)
    s = minimum(@be Mooncake.value_and_gradient!!(cache, f, z) seconds=2)
    println("Mooncake ", pkgversion(Mooncake), " Julia ", VERSION, " ", f, " seconds=", s.time)
end

bench(pow_scalar, [1.7, 1.3])
bench(pow_sum, vcat(0.5 .+ rand(Xoshiro(1), 100), 1.3))
"""

mktempdir() do temp
    for version in (v"0.5.37", v"0.5.74")
        project = joinpath(temp, string(version))
        Pkg.activate(project)
        Pkg.add([Pkg.PackageSpec(; name="Mooncake", version), Pkg.PackageSpec(; name="Chairmarks")])
        run(`$(Base.julia_cmd()) --startup-file=no --project=$project -e $benchmark`)
    end
end
