using Random: Xoshiro
using Test, Turing, Turing.Variational, ReverseDiff
import Optimisers

@model function gdemo()
    s ~ InverseGamma(2, 3)
    m ~ Normal(0, sqrt(s))
    1.5 ~ Normal(m, sqrt(s))
    2.0 ~ Normal(m, sqrt(s))
    return s, m
end

version = VersionNumber(only(ARGS))
@test pkgversion(Optimisers) == version
run_vi() = vi(
    Xoshiro(42), gdemo(), q_fullrank_gaussian, 2;
    adtype=AutoReverseDiff(), show_progress=false,
)

if version == v"0.4.12"
    run_vi()
    println("Full-rank VI completed")
else
    err = try
        run_vi()
        nothing
    catch e
        e
    end
    @test err isa MethodError
    message = sprint(showerror, err)
    println(message)
    @test occursin("Float64", message) && occursin("ForwardDiff.Dual", message)
end
