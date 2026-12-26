module JuliaBUGSMooncakeExt

using JuliaBUGS: JuliaBUGS
using Mooncake: Mooncake

# Mooncake cannot differentiate through an opaque closure, so it calls the source function.
Mooncake.@mooncake_overlay function JuliaBUGS._call_opaque(
    f::JuliaBUGS._OpaqueClosureFunction, a, b
)
    return f.source(a, b)
end

end
