using DynamicPPL, Distributions, Random, Test

revision = only(ARGS)
@assert realpath(dirname(dirname(pathof(DynamicPPL)))) == realpath(revision)
@show revision VERSION

@model child(x) = (x ~ Normal(); x)
@model outer(c) = (a ~ to_submodel(c); a)

@testset "Observation source in equality" begin
    a = child(2.0)
    b = condition(a; x=2.0)
    @show a == b
    @test (a == b) == (revision == "base")
    @test length(Set([a, b])) == (revision == "base" ? 1 : 2)
    @test a == child(2.0)
    @test hash(a) == hash(child(2.0))
    @test outer(b)(Xoshiro(4)) == 2.0
    @test_throws "submodels cannot observe through arguments" outer(a)(Xoshiro(4))
end

function check_scope(label, def)
    try
        model = Base.invokelatest(Core.eval(@__MODULE__, def), 2.0)
        println(label, " evaluation = ", repr(Base.invokelatest(model, Xoshiro(4))))
        return "draws or observes"
    catch err
        println(label, " error = ", sprint(showerror, err))
        return occursin("shadows model argument", sprint(showerror, err)) ? "rejected" : "error"
    end
end

@testset "Shadowing review example and control" begin
    shadowed = check_scope("let", :(@model function example(x)
        let x = missing
            x ~ Normal()
            return x
        end
    end))
    @test shadowed == (revision == "head" ? "rejected" : "error")
    @test check_scope("renamed", :(@model function renamed(x)
        let z = missing
            z ~ Normal()
            return z
        end
    end)) == "draws or observes"
end

check_scope("catch shadowing", :(@model function recovered(x)
    try
        error("use fallback")
    catch x
        x = 3.0
        x ~ Normal()
        return x
    end
end))
check_scope("catch renamed", :(@model function recovered_renamed(data)
    try
        error("use fallback")
    catch x
        x = 3.0
        x ~ Normal()
        return x
    end
end))
