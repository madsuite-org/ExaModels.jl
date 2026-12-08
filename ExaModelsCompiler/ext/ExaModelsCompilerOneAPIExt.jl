"""
Build-time half of `compile_library(...; device = :oneapi)`.

Compiles the kernels of the device tier (`device_common.jl`, shared with the CUDA and
AMDGPU extensions) to SPIR-V, and generates the library code that launches them through
the vendored MiniAOT runtime (`src/miniaot.jl`, with the driver layer
`src/miniaot_oneapi.jl`). SPIR-V plays the role PTX plays for NVIDIA: the Level Zero
driver compiles it for the GPU it runs on when the library first loads a kernel. At run
time the library needs only the Level Zero loader and Intel's GPU driver.

oneAPI.jl is used here only, and only at build time: `oneAPI.compiler_config` and
`oneAPI.KernelState` are the internals touched, so a oneAPI.jl change can break a build
loudly but never a compiled library.
"""
module ExaModelsCompilerOneAPIExt

using ExaModelsCompiler, ExaModels
using oneAPI
import GPUCompiler
using GPUCompiler: LLVM
const EM = ExaModels
const API = LLVM.API
include("llvm_common.jl")

const LP{T} = Core.LLVMPtr{T, 1}

const DEVICE = :oneapi
const DEVICE_NAME = "oneAPI/Level Zero, device 0"
const WITNESS = 3

# ── intrinsics ──────────────────────────────────────────────────────────────────
@inline _tid() = Int(get_global_id())
@inline _bid() = Int(get_group_id())
@inline _lid() = Int(get_local_id())
@inline _w(p::LP{T}, n::Int) where {T} = oneDeviceArray{T, 1, oneAPI.AS.CrossWorkgroup}((n,), p)
Base.@propagate_inbounds _atomic_add!(a, i, v) = (oneAPI.@atomic a[i] += v; nothing)
@inline _shared_f64() = oneLocalArray(Float64, RANK1_SPAN)
@inline _shared_i32() = oneLocalArray(Int32, RANK1_SPAN)
@inline _sync() = barrier(oneAPI.LOCAL_MEM_FENCE)

include("device_common.jl")

# ── SPIR-V emission ─────────────────────────────────────────────────────────────

"""
    spirv(f, argtypes) -> (entry, state_bytes, spirv)

The SPIR-V module of the kernel `f(argtypes...)`, compiled as oneAPI.jl does for the
build machine's GPU. Checked against MiniAOT's calling convention: a leading kernel-state
parameter, then one parameter per non-ghost argument whose size equals the host type's; a
mismatch would otherwise be a silent miscompute. Kernels that need relocated host
addresses are refused: a library has no oneAPI.jl to fill them in.
"""
function spirv(f, argtypes::Tuple)
    job = GPUCompiler.CompilerJob(
        GPUCompiler.methodinstance(typeof(f), Tuple{argtypes...}), oneAPI.compiler_config(oneAPI.device())
    )
    image, entry, sizes, relocs = GPUCompiler.compile(:obj, job) do obj, meta
        (
            Vector{UInt8}(obj), LLVM.name(meta.entry), _param_sizes(meta.ir, meta.entry),
            [string(r) for r in meta.relocations.records],
        )
    end
    isempty(relocs) || error("$(nameof(f)): the kernel needs relocated host addresses: $(join(relocs, "; "))")
    host = [T for T in argtypes if sizeof(T) > 0]
    length(sizes) == length(host) + 1 ||
        error("$(nameof(f)): $(length(sizes)) kernel parameters for $(length(host)) arguments + state")
    sb = sizes[1]
    sb == sizeof(oneAPI.KernelState) || error("$(nameof(f)): kernel state parameter of $sb bytes")
    for (k, (n, T)) in enumerate(zip(sizes[2:end], host))
        n == sizeof(T) || error("$(nameof(f)): kernel parameter $(k + 1) has $n bytes, not sizeof($T) = $(sizeof(T))")
    end
    return entry, sb, image
end

kernel_images() = (; what = "ExaModelsCompilerOneAPIExt; SPIR-V, compiled by the driver on first use", compile = spirv)

ExaModelsCompiler._device_source(::Val{:oneapi}, p::AbstractString, probe) = _device_source_common(p, probe)

end # module
