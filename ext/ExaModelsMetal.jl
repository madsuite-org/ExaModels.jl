module ExaModelsMetal

import ExaModels, Metal

ExaModels.sort!(array::A; lt = isless) where {A<:Metal.MtlArray} =
    copyto!(array, sort!(Array(array); lt = lt))

ExaModels.convert_array(v::Metal.MtlArray, ::Metal.MetalBackend) = v
# A recipe's iterator is an argument placeholder until the core is
# instantiated; `instantiate` converts the computed iterator then.
ExaModels.convert_array(v::ExaModels.AbstractArgNode, ::Metal.MetalBackend) = v
# Metal has no Float64. Data of a core are stored in the core's number type:
# Float64 values in them become that type. Without a core, Float64 becomes Float32.
ExaModels.convert_array(v, ::Metal.MetalBackend) =
    Metal.MtlArray(ExaModels.replace_float_64_by_32.(v))
ExaModels.convert_array(v, ::Metal.MetalBackend, ::Type{T}) where {T <: AbstractFloat} =
    Metal.MtlArray((x -> ExaModels.replace_float64(x, T)).(v))
ExaModels.convert_array(v::Metal.MtlArray, ::Metal.MetalBackend, ::Type{T}) where {T <: AbstractFloat} = v
ExaModels.convert_array(v::ExaModels.AbstractArgNode, ::Metal.MetalBackend, ::Type{T}) where {T <: AbstractFloat} = v

# A core requested in Float64 stores Float32, or MultiFloats' Float32x2 (two
# Float32, about the accuracy of Float64) when MultiFloats is loaded.
ExaModels.target_type(::Metal.MetalBackend, ::Type{Float64}) = ExaModels.float64_emulation(Float32)

ExaModels.default_T(::Metal.MetalBackend) = Float32

end # module
