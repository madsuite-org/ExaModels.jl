module ExaModelsMetal

import ExaModels, Metal

ExaModels.sort!(array::A; lt = isless) where {A<:Metal.MtlArray} =
    copyto!(array, sort!(Array(array); lt = lt))

ExaModels.convert_array(v::Metal.MtlArray, ::Metal.MetalBackend) = v
# A recipe's iterator is an argument placeholder until the core is
# instantiated; `instantiate` converts the computed iterator then.
ExaModels.convert_array(v::ExaModels.AbstractArgNode, ::Metal.MetalBackend) = v
# Metal has no Float64. Float64 data become MultiFloats' Float32x2 (two Float32,
# about the accuracy of Float64) when MultiFloats is loaded, and Float32 otherwise.
function metal_float64_type()
    ext = Base.get_extension(ExaModels, :ExaModelsMultiFloats)
    return ext === nothing ? Float32 : ext.MultiFloats.Float32x2
end
function ExaModels.convert_array(v, ::Metal.MetalBackend)
    S = metal_float64_type()
    return Metal.MtlArray((x -> ExaModels.replace_float64(x, S)).(v))
end

ExaModels.default_T(::Metal.MetalBackend) = Float32

end # module
