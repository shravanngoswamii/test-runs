using AbstractMCMC
using AbstractMCMC: SamplingOutput
using MCMCChains
using Random
using Test

const revision = only(ARGS)
println(
    "Julia ", VERSION, " | ", revision,
    " | AbstractMCMC ", pkgversion(AbstractMCMC),
    " | MCMCChains ", pkgversion(MCMCChains),
)

function pr_example()
    output = SamplingOutput(reshape([(x = [i, i + 1],) for i in 1:4], 4, 1); iterations = 3:2:9)
    chain = SamplingChains(output)
    selected = chain[[1, 3], 1]
    return selected[2, 1].x, range(selected)
end

if revision == "base"
    @testset "PR example on base" begin
        @test !isdefined(MCMCChains, :SamplingChains)
        err = try
            pr_example()
            nothing
        catch e
            e
        end
        println("base PR example: ", err === nothing ? "ran" : sprint(showerror, err))
        @test err isa UndefVarError
    end
    exit()
end

struct Toy <: AbstractMCMC.AbstractModel end
struct Walk <: AbstractMCMC.AbstractSampler end

function AbstractMCMC.step(rng::AbstractRNG, ::Toy, ::Walk; kwargs...)
    draw = (x = randn(rng, 2), n = 0)
    return draw, draw
end
function AbstractMCMC.step(rng::AbstractRNG, ::Toy, ::Walk, state; kwargs...)
    draw = (x = state.x .+ randn(rng, 2), n = state.n + 1)
    return draw, draw
end

function outcome(f)
    try
        return (:ok, f())
    catch e
        return (:error, typeof(e), first(split(sprint(showerror, e), '\n')))
    end
end

function same_output(a::SamplingOutput, b::SamplingOutput)
    return typeof(a) == typeof(b) &&
           a.samples == b.samples &&
           parent(a.samples) === parent(b.samples) &&
           a.iterations == b.iterations &&
           isequal(a.sampling_stats, b.sampling_stats) &&
           all(map(===, a.sampler_states, b.sampler_states))
end

output = sample(
    Xoshiro(1), Toy(), Walk(), MCMCSerial(), 9, 3;
    chain_type = SamplingOutput, save_state = true, discard_initial = 4, thinning = 3,
    progress = false,
)
irregular = SamplingOutput(
    output.samples;
    iterations = [2, 3, 5, 8, 13, 21, 34, 55, 89],
    sampling_stats = output.sampling_stats,
    sampler_states = output.sampler_states,
)
println("output iterations: ", output.iterations, " | sample matrix ", typeof(output.samples))

check_promises() = @testset "SamplingChains at $(revision)" begin
    @testset "PR example" begin
        x, labels = pr_example()
        println("PR example: x = ", x, ", range = ", labels)
        @test x == [3, 4]
        @test labels == [3, 7]
    end

    @testset "selection delegates to SamplingOutput" begin
        mask = isodd.(1:9)
        selectors = [
            (2, 3), (true, 1), (:, :), (1:2:5, :), ([1, 4, 7], [3, 1]), ([2, 5], 2),
            (4, [1, 2]), (Int[], :), (:, Int[]), (mask, :), (:, [true, false, true]),
            ([1, 1, 2], 1), ([5, 2], 1), (9:-1:1, :), (:, [2, 2]), (:, [3, 1, 2]),
            (10, 1), (0, 1), ([0, 1], :), (:, 4), (UInt8(2), 0x01),
        ]
        for source in (output, irregular)
            chain = SamplingChains(source)
            for (rows, cols) in selectors
                via_chain = outcome(() -> chain[rows, cols])
                direct = outcome(() -> source[rows, cols])
                label = "$(source === output ? "regular" : "irregular") [$(repr(rows)), $(repr(cols))]"
                if direct[1] === :error
                    println(rpad(label, 52), "both error: ", via_chain[1] === :error ? via_chain[2] : "NO, chain returned $(typeof(via_chain[2]))", " / ", direct[2])
                    @test via_chain[1] === :error && via_chain[2] == direct[2]
                elseif direct[2] isa SamplingOutput
                    ok = via_chain[1] === :ok && via_chain[2] isa SamplingChains &&
                         same_output(via_chain[2].output, direct[2])
                    println(rpad(label, 52), "wrapped ", size(direct[2]), " range=", direct[2].iterations, ok ? "" : "  MISMATCH")
                    @test ok
                    ok && @test range(via_chain[2]) == direct[2].iterations
                else
                    println(rpad(label, 52), "draw n=", direct[2].n)
                    @test via_chain[1] === :ok && via_chain[2] === direct[2]
                end
            end
        end
        chain = SamplingChains(irregular)
        @test chain[begin, end] === irregular.samples[1, 3]
        @test same_output(chain[end, :].output, irregular[9, :])
        @test same_output(chain[begin:2:end, end].output, irregular[1:2:9, 3])
    end

    @testset "slice of a slice keeps values, labels, storage and chain metadata" begin
        for source in (output, irregular)
            chain = SamplingChains(source)
            first_slice = chain[[2, 4, 5, 7, 9], [3, 1]]
            second_slice = first_slice[[1, 3, 5], [2]]
            expected = source[[2, 5, 9], [1]]
            @test same_output(second_slice.output, expected)
            @test same_output(second_slice.output, source[[2, 4, 5, 7, 9], [3, 1]][[1, 3, 5], [2]])
            @test parent(second_slice.output.samples) === source.samples
            @test range(second_slice) == source.iterations[[2, 5, 9]]
            @test second_slice[3, 1] === source.samples[9, 1]
            @test second_slice.output.sampler_states[1] === source.sampler_states[1]
            @test second_slice.output.sampling_stats == source.sampling_stats[[1]]
            println("nested ", source === output ? "regular" : "irregular", " range: ", range(second_slice))
        end
    end

    @testset "single chain" begin
        single = sample(Xoshiro(3), Toy(), Walk(), 6; chain_type = SamplingOutput, save_state = true, progress = false)
        chain = SamplingChains(single)
        @test size(chain) == (6, 1)
        selected = chain[2:2:6, 1]
        @test size(selected) == (3, 1)
        @test range(selected) == 2:2:6
        @test selected[3, 1] === single.samples[6, 1]
        @test chain[end, end] === single.samples[6, 1]
        @test selected.output.sampler_states[1] === single.sampler_states[1]
    end

    @testset "saved states are the ends of the original runs" begin
        chain = SamplingChains(output)
        selected = chain[[2, 5], [3, 1]]
        @test [state.n + 1 for state in selected.output.sampler_states] == fill(last(output.iterations), 2)
        @test all(map(===, selected.output.sampler_states, output.sampler_states[[3, 1]]))
        resumed = sample(
            Xoshiro(2), Toy(), Walk(), MCMCSerial(), 2, 2;
            initial_state = selected.output.sampler_states, chain_type = SamplingOutput, progress = false,
        )
        direct = sample(
            Xoshiro(2), Toy(), Walk(), MCMCSerial(), 2, 2;
            initial_state = output.sampler_states[[3, 1]], chain_type = SamplingOutput, progress = false,
        )
        @test resumed.samples == direct.samples
        @test [draw.n for draw in resumed.samples[1, :]] == fill(last(output.iterations), 2)
        println("resumed first n: ", [draw.n for draw in resumed.samples[1, :]], " | last original iteration ", last(output.iterations))
    end

    @testset "selections share the original storage" begin
        source = SamplingOutput(copy(irregular.samples); iterations = irregular.iterations)
        nested = SamplingChains(source)[[2, 5, 9], :][2:3, [1]]
        source.samples[5, 1].x[1] = 123.0
        source.samples[9, 1] = (x = [0.0, 0.0], n = -1)
        @test nested[1, 1].x[1] == 123.0
        @test nested[2, 1].n == -1
    end
end

println("\n# Methods inherited through AbstractChains or missing on the wrapper")
chain = SamplingChains(output)
probes = [
    "chainscat(chain, chain)" => () -> AbstractMCMC.chainscat(chain, chain),
    "chainscat(output, output)" => () -> AbstractMCMC.chainscat(output, output),
    "chainsstack([chain, chain])" => () -> AbstractMCMC.chainsstack([chain, chain]),
    "chainsstack([output, output])" => () -> AbstractMCMC.chainsstack([output, output]),
    "to_samples(Any, chain)" => () -> AbstractMCMC.to_samples(Any, chain),
    "to_samples(Any, output)" => () -> AbstractMCMC.to_samples(Any, output),
    "convert(SamplingChains, output)" => () -> convert(SamplingChains, output),
    "Chains(chain)" => () -> Chains(chain),
    "summarystats(chain)" => () -> MCMCChains.summarystats(chain),
    "ess(chain)" => () -> MCMCChains.ess(chain),
    "length(chain)" => () -> length(chain),
    "collect(chain)" => () -> collect(chain),
    "sample(...; chain_type=SamplingChains)" =>
        () -> sample(Xoshiro(4), Toy(), Walk(), 3; chain_type = SamplingChains, progress = false),
    "sample(..., MCMCSerial(), 3, 2; chain_type=SamplingChains)" =>
        () -> sample(Xoshiro(4), Toy(), Walk(), MCMCSerial(), 3, 2; chain_type = SamplingChains, progress = false),
    "sample(..., MCMCSerial(), 3, 2; chain_type=SamplingOutput)" =>
        () -> sample(Xoshiro(4), Toy(), Walk(), MCMCSerial(), 3, 2; chain_type = SamplingOutput, progress = false),
]
for (name, f) in probes
    result = outcome(f)
    if result[1] === :ok
        value = result[2]
        println(rpad(name, 62), "returns ", value isa Type ? value : typeof(value), value isa AbstractArray ? " size $(size(value))" : "")
    else
        println(rpad(name, 62), "throws ", result[2], ": ", result[3])
    end
end

println("\n# Display")
large = sample(Xoshiro(5), Toy(), Walk(), MCMCSerial(), 1000, 4; chain_type = SamplingOutput, progress = false)
for (name, value) in ("SamplingOutput" => large, "SamplingChains" => SamplingChains(large))
    for context in (nothing, (:limit => true, :displaysize => (24, 80)))
        shown = context === nothing ? sprint(show, MIME"text/plain"(), value) :
                sprint(show, MIME"text/plain"(), value; context)
        println(name, context === nothing ? " text/plain: " : " text/plain in a REPL-sized limited context: ",
            length(shown), " characters, ", count('\n', shown) + 1, " lines")
        println("  starts: ", repr(first(shown, 160)))
    end
end

println("\n# Method ambiguities involving SamplingChains")
ambiguities = filter(Test.detect_ambiguities(MCMCChains; recursive = true)) do (a, b)
    occursin("SamplingChains", string(a.sig)) || occursin("SamplingChains", string(b.sig))
end
println(isempty(ambiguities) ? "none" : ambiguities)

println()
check_promises()
