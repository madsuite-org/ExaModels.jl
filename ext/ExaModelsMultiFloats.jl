module ExaModelsMultiFloats

# Loaded with MultiFloats: Float32x2 (two Float32, about the accuracy of Float64)
# stands in for Float64 where only Float32 is available. A backend without Float64
# (Metal) stores a core requested in Float64 in this type.

import ExaModels, MultiFloats

ExaModels.float64_emulation(::Type{Float32}) = MultiFloats.Float32x2

end # module
