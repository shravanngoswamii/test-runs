# Turing main with FlexiChains removed and MCMCChains as a dependency and the default.
set -e
cd "$1"
sed -i '/FlexiChains/d; /^TuringMCMCChainsExt/d' Project.toml
sed -i '/^MCMCChains = "c7f686f2/d; s/^MCMCChains = "5, 6, 7"/MCMCChains = "8.2"/' Project.toml
sed -i 's/^LogDensityProblems = "6fdf6af0.*/&\nMCMCChains = "c7f686f2-ff18-58e9-bc7b-31028e88f75d"/' Project.toml
sed -i 's/^AdvancedHMC = "0\..*/AdvancedHMC = "0.9"/; s/^AdvancedMH = "0\..*/AdvancedMH = "0.9"/; s/^DynamicPPL = "0\..*/DynamicPPL = "=0.42.15"/' Project.toml
rm ext/TuringMCMCChainsExt.jl
sed -i 's/^using FlexiChains$/using MCMCChains: MCMCChains, Chains, Chains2/; s/# FlexiChains re-export/# MCMCChains re-export/; s/^    VNChain$/    Chains,\n    Chains2/' src/Turing.jl
sed -i 's/^using FlexiChains: FlexiChains, VNChain/using MCMCChains: MCMCChains/; s/^const DEFAULT_CHAIN_TYPE = VNChain/const DEFAULT_CHAIN_TYPE = MCMCChains.Chains/' src/mcmc/Inference.jl
sed -i '/^    Turing.loadstate(chain::FlexiChain/,/^end$/d' src/mcmc/Inference.jl
perl -0pi -e 's/const DEFAULT_CHAIN_TYPE = MCMCChains.Chains\n\n"""\n/const DEFAULT_CHAIN_TYPE = MCMCChains.Chains\n/' src/mcmc/Inference.jl
git diff
