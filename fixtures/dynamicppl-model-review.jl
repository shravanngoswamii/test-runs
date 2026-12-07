using DynamicPPL, Distributions, Random, Test, ForwardDiff
using AbstractPPL: of, @of

revision = only(ARGS)
@assert realpath(dirname(dirname(pathof(DynamicPPL)))) == realpath(revision)
@show revision VERSION
const seed = 4
const with_args = isdefined(DynamicPPL, :with_arguments)

function probe(f, label)
    try
        println(label, " = ", repr(f()))
    catch err
        println(label, " = ", sprint(showerror, err))
    end
    flush(stdout)
end

@model function entries(x)
    for i in eachindex(x)
        x[i] ~ Normal()
    end
    return x
end
@model function local_entries()
    x = zeros(3)
    for i in eachindex(x)
        x[i] ~ Normal()
    end
    return x
end
@model function body_sees(x)
    was_missing = ismissing(x)
    x ~ Normal()
    return was_missing, x
end
@model leaf(y) = (y ~ Normal(); y)
@model nested(child) = (a ~ to_submodel(child); a)
@model keyword_splat(; kw...) = kw ~ product_distribution((y=Normal(),))
@model function positional_splat(xs...)
    for i in eachindex(xs)
        xs[i] ~ Normal()
    end
    return xs
end

probe("argument element binding") do
    condition(entries([1.0, 2.0]), @varname(x[1]) => 5.0)(Xoshiro(seed))
end
probe("argument element removal") do
    decondition(entries([1.0, 2.0]), @varname(x[1]))(Xoshiro(seed))
end
probe(() -> fix(body_sees(missing); x=0.0)(Xoshiro(seed)), "bound argument before tilde")
probe("successive binding") do
    condition(condition(local_entries(); x=[5., 6., 7.]), @varname(x[1]) => 1.5)(Xoshiro(seed))
end
probe(() -> nested(leaf(2.0))(Xoshiro(seed)), "child argument observation")
probe("parent over child") do
    condition(nested(leaf(2.0)), @varname(a.y) => 3.0)(Xoshiro(seed))
end
probe("parent removal then rebind") do
    m = decondition(nested(leaf(2.0)), @varname(a.y))
    (Tuple(keys(rand(Xoshiro(seed), m))), condition(m, @varname(a.y) => 3.0)(Xoshiro(seed)))
end
probe("unbound argument removal") do
    m = leaf(missing)
    decondition(m, @varname(y)) === m
end
probe(() -> keyword_splat(; y=2.0)(Xoshiro(seed)), "keyword splat")
probe(() -> positional_splat(1.0, 2.0)(Xoshiro(seed)), "positional splat")
probe("constructor for the generated evaluator") do
    m = leaf(2.0)
    Model{false}(m.f, m.args, m.defaults, m.context; args_on_lhs=(:y,))(Xoshiro(seed))
end

@model function shift_bound(x)
    x[1] += 1
    x[1] ~ Normal()
    return x[1]
end
for bind in (condition, fix)
    probe("$bind whole argument repeated evaluation") do
        data = [2.0]
        m = bind(shift_bound([missing]); x=data)
        (m(Xoshiro(seed)), m(Xoshiro(seed)), data)
    end
end
probe("likelihood repeated evaluation") do
    data = [2.0]
    m = condition(shift_bound([missing]); x=data)
    (loglikelihood(m, (;)), loglikelihood(m, (;)), data)
end

if with_args
    probe("preserved bindings with new arguments") do
        m = condition(entries([1.0, 2.0]), @varname(x[1]) => 5.0)
        DynamicPPL.with_arguments(m, (; x=[10.0, 20.0]))(Xoshiro(seed))
    end
    probe("rebound element type") do
        m = condition(entries([1.0, 2.0]), @varname(x[1]) => 0.1)
        DynamicPPL.with_arguments(m, (; x=Float32[1, 2]))(Xoshiro(seed))
    end
    probe("direct element type") do
        condition(entries(Float32[1, 2]), @varname(x[1]) => 0.1)(Xoshiro(seed))
    end
    probe("argument replacement through missing") do
        m = decondition(entries([1.0, 2.0]), @varname(x[1]))
        final = (; x=[10.0, 2.0])
        direct = DynamicPPL.with_arguments(m, final)
        intermediate = DynamicPPL.with_arguments(m, (; x=[missing, 2.0]))
        indirect = DynamicPPL.with_arguments(intermediate, final)
        (Tuple(keys(rand(Xoshiro(seed), direct))), Tuple(keys(rand(Xoshiro(seed), indirect))))
    end
    probe("observed argument contents after evaluation") do
        caller = [2.0]
        m = condition(shift_bound([missing]); x=caller)
        before = copy(DynamicPPL.conditioned(m)[@varname(x)])
        m(Xoshiro(seed))
        (before, DynamicPPL.conditioned(m)[@varname(x)], caller)
    end
end

@model function density_model(x)
    mu ~ Normal()
    for i in eachindex(x)
        x[i] ~ Normal(mu)
    end
end
probe("density and gradient with one bound and one latent entry") do
    m = condition(density_model([1.0, missing]), @varname(x[1]) => 3.0)
    f(mu) = logjoint(m, (; mu, x=[0.0, 1.5]))
    (f(0.5), ForwardDiff.derivative(f, 0.5))
end

@model function shadowed(x)
    let x = missing
        x ~ Normal()
        return x
    end
end
@model function renamed(data)
    let x = missing
        x ~ Normal()
        return x
    end
end
probe(() -> shadowed(2.0)(Xoshiro(seed)), "shadowed tilde")
probe(() -> renamed(2.0)(Xoshiro(seed)), "renamed tilde")

@model function matrix_child(child)
    p = zeros(2, 2)
    p[3] ~ to_submodel(child)
    return p[3]
end
for (bind, remove, role) in ((condition, decondition, "condition"), (fix, unfix, "fix"))
    m = nested(matrix_child(bind(leaf(missing); y=2.0)))
    for (selector, form) in ((@varname(a.p[3].y), "linear"), (@varname(a.p[1, 2].y), "Cartesian"))
        probe("nested $role removal with $form index") do
            Tuple(keys(rand(Xoshiro(seed), remove(m, selector))))
        end
    end
end

struct MissingRecord
    a::Missing
end
@model whole_record(x) = (x ~ product_distribution((a=Normal(),)); x)
probe(() -> whole_record(MissingRecord(missing))(Xoshiro(seed)), "whole all-missing struct")
probe(() -> whole_record((a=missing,))(Xoshiro(seed)), "whole all-missing named tuple")

using AbstractPPL: AbstractPPL
using ADTypes: AutoForwardDiff

@model function prepared_measurements(readings)
    offset ~ Normal(0.0, 2.0)
    signal ~ Normal(0.0, 3.0)
    for i in eachindex(readings)
        readings[i] ~ Normal(signal + offset, 1.0)
    end
end

@testset "Preparing a conditioned model for gradient evaluation" begin
    readings = [1.0, 2.0]
    model = fix(prepared_measurements(readings); offset=0.5)
    for observations in (readings, [1.0, 3.0])
        if observations !== readings && !with_args
            continue
        end
        fitted = observations === readings ? model :
            condition(model, @varname(readings[2]) => observations[2])
        ldf = AbstractPPL.prepare(fitted, [0.25]; adtype=AutoForwardDiff())
        for signal in (0.25, -0.75, 0.25)
            expected_val = logpdf(Normal(0.0, 3.0), signal) +
                sum(y -> logpdf(Normal(signal + 0.5, 1.0), y), observations)
            expected_grad = -signal / 9 + sum(y -> y - signal - 0.5, observations)
            value, grad = AbstractPPL.value_and_gradient!!(ldf, [signal])
            @test value ≈ expected_val
            @test only(grad) ≈ expected_grad
            @test ldf([signal]) ≈ expected_val
        end
    end
    @test readings == [1.0, 2.0]
end
