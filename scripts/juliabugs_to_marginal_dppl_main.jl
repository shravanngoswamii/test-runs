# The DynamicPPL extension tests of JuliaBUGS #540 on DynamicPPL's main branch.
using Pkg
Pkg.add(; url="https://github.com/TuringLang/DynamicPPL.jl", rev="main")
Pkg.add([
    "ADTypes", "AbstractMCMC", "AbstractPPL", "AdvancedHMC", "Bijectors", "Distributions",
    "ForwardDiff", "LogDensityProblems", "Mooncake", "StableRNGs",
])
Pkg.status()

using Test, Random, LinearAlgebra
using ADTypes, AbstractMCMC, AbstractPPL, AdvancedHMC, Bijectors, Distributions
using ForwardDiff, JuliaBUGS, LogDensityProblems, Mooncake, StableRNGs

include(joinpath(@__DIR__, "..", "jb", "JuliaBUGS", "test", "ext", "JuliaBUGSDynamicPPLExt.jl"))
