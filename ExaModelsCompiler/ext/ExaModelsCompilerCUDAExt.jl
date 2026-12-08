"""
Build-time half of `compile_library(...; device = :cuda)`.

Compiles ExaModels' per-element evaluation (`f(itr[I], x, θ)`, `grpass`, `jrpass`,
`hrpass0`) into PTX kernels, one set per block, and generates the library code that
launches them through the vendored MiniAOT runtime (`src/miniaot.jl`, with the driver
layer `src/miniaot_cuda.jl`). The kernels and the generator are shared with the other
device extensions (`device_common.jl`); this file holds the CUDA intrinsics and PTX
emission.

Kernels are generic: the block function, its data (a range by value, or a device
pointer and length), constraint dims and every array arrive as arguments.  So the
PTX depends only on TYPES, never on sizes, and one library serves every instance.

CUDA.jl (CUDACore) is used here only.  The public pieces are `GPUCompiler.compile` and
`GPUCompiler.CompilerJob`; `CUDACore.compiler_config` and `CUDACore.methodinstance`
are the only internals touched, and only at build time, so a CUDA.jl change can
break a build loudly but never a compiled library.
"""
module ExaModelsCompilerCUDAExt

using ExaModelsCompiler, ExaModels
using CUDACore
import GPUCompiler
const EM = ExaModels

const LP{T} = Core.LLVMPtr{T, 1}
const PTX_ARCH = v"7.0"     # lowest target; the driver compiles the PTX for newer GPUs
# The PTX ISA version, fixed: left to CUDACore it is the newest the build machine's toolkit
# supports, and a driver older than that toolkit cannot load the library (PTX 9.4 from a
# CUDA 13.2 build fails on a CUDA 13.0 driver). 8.1 is CUDA 12.1's (driver R530 or newer);
# it is the first that allows kernel parameters larger than 4352 bytes, which the kernels of
# models with large merged blocks need.
const PTX_ISA = v"8.1"

const DEVICE = :cuda
const DEVICE_NAME = "CUDA, device 0, primary context"
const WITNESS = 1

# ── intrinsics ──────────────────────────────────────────────────────────────────
@inline _tid() = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
@inline _bid() = Int(blockIdx().x)
@inline _lid() = Int(threadIdx().x)
@inline _w(p::LP{T}, n::Int) where {T} = CuDeviceArray{T, 1, CUDACore.AS.Global}(p, (n,))
@inline _atomic_add!(a, i, v) = (CUDACore.@atomic a[i] += v; nothing)
@inline _shared_f64() = CUDACore.CuStaticSharedArray(Float64, RANK1_SPAN)
@inline _shared_i32() = CUDACore.CuStaticSharedArray(Int32, RANK1_SPAN)
@inline _sync() = CUDACore.sync_threads()

include("device_common.jl")

# ── PTX emission ────────────────────────────────────────────────────────────────
const DRIVER_SYMBOLS = ("vprintf",)          # unresolved externs the driver provides

function _param_bytes(p::AbstractString)
    m = match(r"\.b8\s+\S+\[(\d+)\]", p)
    m !== nothing && return parse(Int, m.captures[1])
    m = match(r"\.param\s+\.(?:u|s|b|f)(\d+)\s", p)
    m !== nothing && return parse(Int, m.captures[1]) ÷ 8
    error("cannot size PTX parameter: $p")
end

"""
    ptx(f, argtypes) -> (entry, state_bytes, ptx)

PTX for `f(argtypes...)`, checked against MiniAOT's calling convention: a leading
kernel-state parameter, then one parameter per non-ghost argument whose size equals
the host type's.  A mismatch here would otherwise be a silent miscompute.
"""
function ptx(f, argtypes::Tuple)
    job = GPUCompiler.CompilerJob(
        CUDACore.methodinstance(typeof(f), Tuple{argtypes...}),
        CUDACore.compiler_config(CUDACore.device(); arch = PTX_ARCH, ptx = PTX_ISA)
    )
    asm, _ = CUDACore.JuliaContext() do ctx
        GPUCompiler.compile(:asm, job)
    end
    for e in eachmatch(r"\.extern[^\n]*?(\w+)\(", asm)
        e.captures[1] in DRIVER_SYMBOLS || error("$(nameof(f)): PTX needs unresolved `$(e.captures[1])`")
    end
    m = match(r"\.entry\s+(\S+)\(([^)]*)\)", asm)
    m === nothing && error("$(nameof(f)): no .entry in PTX")
    params = split(strip(m.captures[2]), ",\n")
    host = [T for T in argtypes if sizeof(T) > 0]
    length(params) == length(host) + 1 ||
        error("$(nameof(f)): $(length(params)) PTX parameters for $(length(host)) arguments + state")
    for (p, T) in zip(params[2:end], host)
        _param_bytes(p) == sizeof(T) || error("$(nameof(f)): PTX parameter `$p` is not sizeof($T) = $(sizeof(T))")
    end
    return String(m.captures[1]), _param_bytes(params[1]), asm
end

kernel_images(archs) = (; what = "ExaModelsCompilerCUDAExt; PTX $(PTX_ISA) for sm_$(PTX_ARCH.major)$(PTX_ARCH.minor)+", compile = ptx)

ExaModelsCompiler._device_source(::Val{:cuda}, p::AbstractString, probe; archs = nothing) =
    _device_source_common(p, probe, archs)

end # module
