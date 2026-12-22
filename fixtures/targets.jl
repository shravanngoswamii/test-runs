# What still converts to a chain type other than MCMCChains.
include("common.jl")
using AbstractMCMC, DynamicPPL, FlexiChains, Random, Test
using AbstractMCMC: SamplingOutput
using DynamicPPL: VarNamedTuple, ParamsWithStats
for m in (AbstractMCMC, DynamicPPL, FlexiChains)
    println(m, " ", pkgversion(m))
end
out = SamplingOutput([ParamsWithStats(VarNamedTuple(; x=randn(2)), (; lp=1.0)) for _ in 1:5, _ in 1:2]; iterations=11:2:19)
t(() -> size(convert(VNChain, out)), "convert(VNChain, output)")
t(() -> collect(FlexiChains.iter_indices(convert(VNChain, out))), "convert: iterations")
t(() -> size(AbstractMCMC.from_samples(VNChain, out.samples)), "from_samples(VNChain, output.samples)")
t(() -> collect(FlexiChains.iter_indices(AbstractMCMC.from_samples(VNChain, out.samples))), "from_samples: iterations")
# A chain package following the AbstractMCMC 5.20.1 docs.
struct MyChains <: AbstractMCMC.AbstractChains
    d::Any
end
Base.convert(::Type{MyChains}, o::SamplingOutput) = MyChains(o.samples)
t(() -> convert(MyChains, out) isa MyChains, "documented convert, DynamicPPL draws")
