module ExaModelsMultiFloats

# Loaded with MultiFloats. ExaModelsMetal looks this extension up to store Float64 data
# of models on Metal, which has no Float64, as MultiFloats' Float32x2 instead of Float32.

import ExaModels, MultiFloats

end # module
