# Replay test/advanced_mh.jl from the random states of two failing CI runs, printing the start.
using Test
using ADTypes, AbstractPPL, Bijectors, Distributions, JuliaBUGS, JuliaBUGS.BUGSPrimitives
using JuliaBUGS.BUGSPrimitives: mean
using LinearAlgebra, LogDensityProblems, OrderedCollections, Random, StableRNGs
using AbstractMCMC, AdvancedHMC, AdvancedMH, FlexiChains, MCMCChains, ForwardDiff, ReverseDiff

JuliaBUGS.@bugs_primitive Beta Bernoulli Categorical Exponential Gamma InverseGamma Normal Uniform LogNormal Poisson

const FILE = joinpath("jb", "JuliaBUGS", "test", "advanced_mh.jl")
const MARK = "        accepted = 0\n"
source = read(FILE, String)
@assert count(MARK, source) == 1
const PRINT = """        println("START x = ", generated.evaluation_env.x, " y = ", generated.evaluation_env.y)\n"""
const RANDOM_START = replace(source, MARK => PRINT * MARK)

const OLD = "            counts_and_means((;), 3), JuliaBUGS.UseGeneratedLogDensityFunction()\n"
@assert count(OLD, source) == 1
const NEW = """            initialize!(counts_and_means((;), 3), (; x=ones(Int, 3), y=ones(3))),
            JuliaBUGS.UseGeneratedLogDensityFunction(),
"""
const FIXED_START = replace(RANDOM_START, OLD => NEW)

const STATES = [
    Xoshiro(0x7c60fdd8d4d59e28, 0xe74f247e1f571714, 0xca08b2dbcc6cc164, 0x6e85815bd86a0e1c, 0x2a2073211be10d1c),
    Xoshiro(0x25398911ffb53c17, 0x581c5f6595fec15b, 0x55ea2336061f1225, 0xde3d78c65f5e6c67, 0xeecfa4bd7be1d1b2),
]
for (name, code) in (("random start", RANDOM_START), ("fixed start", FIXED_START)), (i, state) in enumerate(STATES)
    println("==== ", name, ", failing run ", i)
    try
        @testset rng = copy(state) "replay" begin
            include_string(Main, code, FILE)
        end
    catch e
        println("RESULT ", name, " ", i, ": ", first(sprint(showerror, e), 120))
        continue
    end
    println("RESULT ", name, " ", i, ": passed")
end
