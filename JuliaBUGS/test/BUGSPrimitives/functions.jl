@testset "inprod(a,b)" begin
    A = [3, 0.7, 6]
    B = [2.6, 1.3, 3]
    @test JuliaBUGS.BUGSPrimitives.inprod(A, B) == 26.71
end

@testset "step(x)" begin
    @test JuliaBUGS.BUGSPrimitives._step.([-1, 0, 1]) == [0, 1, 1]
    model_def = @bugs begin
        count ~ dpois(1)
        included = step(count - 1)
    end
    model = compile(model_def, (; count=1))
    env = Base.invokelatest(
        JuliaBUGS.Model.forward_sample_generated_quantities!!, StableRNG(42), model
    )
    included = AbstractPPL.getvalue(env, @varname(included))
    println("Parsed step(count - 1) at count=1: ", included)
    @test included == 1
end
