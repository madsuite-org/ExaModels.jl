"""
Build-time half of `compile_library(...; device = :amdgpu)`.

Compiles the kernels of the device tier (`device_common.jl`, shared with the CUDA
extension) into HSA code objects, and generates the library code that launches them
through the vendored MiniAOT runtime (`src/miniaot.jl`, with the driver layer
`src/miniaot_amdgpu.jl`). At run time the library needs only ROCm's HIP runtime.

A code object is native to one GPU architecture, so each kernel is built once per
entry of `device_archs` (default: the build machine's GPU), and the library loads the
first one the GPU accepts.

AMDGPU.jl is used here only, and only at build time: `AMDGPU.Compiler.compiler_config`,
`parse_llvm_features` and `create_executable` are the internals touched, so an AMDGPU.jl
change can break a build loudly but never a compiled library.
"""
module ExaModelsCompilerAMDGPUExt

using ExaModelsCompiler, ExaModels
using AMDGPU
import GPUCompiler
const EM = ExaModels

const LP{T} = Core.LLVMPtr{T, 1}

const DEVICE = :amdgpu
const DEVICE_NAME = "ROCm/HIP, device 0"
const WITNESS = 2

# ── intrinsics ──────────────────────────────────────────────────────────────────
@inline _tid() = (workgroupIdx().x - Int32(1)) * workgroupDim().x + workitemIdx().x
@inline _bid() = Int(workgroupIdx().x)
@inline _lid() = Int(workitemIdx().x)
@inline _w(p::LP{T}, n::Int) where {T} = ROCDeviceArray{T, 1, AMDGPU.Device.AS.Global}((n,), p)
@inline _atomic_add!(a, i, v) = (AMDGPU.@atomic a[i] += v; nothing)
@inline _shared_f64() = AMDGPU.@ROCStaticLocalArray(Float64, RANK1_SPAN, false)
@inline _shared_i32() = AMDGPU.@ROCStaticLocalArray(Int32, RANK1_SPAN, false)
@inline _sync() = AMDGPU.sync_workgroup()

include("device_common.jl")

# ── code object emission ────────────────────────────────────────────────────────

# Wave64 on GCN/CDNA (gfx8, gfx9), wave32 on RDNA (gfx10 and later): what HIP compiles
# for by default, and what the hardware launches.
_wave64(arch::AbstractString) = startswith(arch, "gfx8") || startswith(arch, "gfx9")

# The build machine GPU's configuration, retargeted to `arch`: only the ISA, its features
# and the wavefront size change.
function _config(arch::AbstractString)
    cfg = AMDGPU.Compiler.compiler_config(AMDGPU.device())
    isa, features = AMDGPU.Compiler.parse_llvm_features(String(arch))
    w64 = _wave64(isa)
    features = (isempty(features) ? "" : "$features,") *
        (w64 ? "-wavefrontsize32,+wavefrontsize64" : "+wavefrontsize32,-wavefrontsize64")
    target = _with(cfg.target; dev_isa = isa, features)
    params = _with(cfg.params; wavefrontsize64 = w64)
    return GPUCompiler.CompilerConfig(cfg; target, params)
end
# `x` with the named fields replaced: field by field, so it holds across versions that add fields
_with(x::T; kw...) where {T} = T((get(kw, f, getfield(x, f)) for f in fieldnames(T))...)

# The parameters of a kernel's `define` line, split at top-level commas.
function _llvm_params(def::AbstractString)
    i = findfirst('(', def)
    depth, start, out = 0, i + 1, String[]
    for k in (i + 1):lastindex(def)
        c = def[k]
        if c in "([{<"
            depth += 1
        elseif c in ")]}>"
            depth == 0 && (push!(out, strip(def[start:prevind(def, k)])); break)
            depth -= 1
        elseif c == ',' && depth == 0
            push!(out, strip(def[start:prevind(def, k)])); start = nextind(def, k)
        end
    end
    return out
end

const _SCALAR_BYTES = Dict(
    "i8" => 1, "i16" => 2, "i32" => 4, "i64" => 8, "float" => 4, "double" => 8,
    "ptr" => 8,
)
function _param_bytes(p::AbstractString)
    if occursin("byref(", p)
        m = match(r"dereferenceable\((\d+)\)", p)
        m === nothing && error("cannot size kernel parameter: $p")
        return parse(Int, m.captures[1])
    end
    m = match(r"^\[(\d+) x (\w+)\]", p)
    m !== nothing && return parse(Int, m.captures[1]) * _SCALAR_BYTES[m.captures[2]]
    return _SCALAR_BYTES[first(split(p))]
end

"""
    hsaco(f, argtypes, arch) -> (entry, state_bytes, code_object)

The HSA code object of `f(argtypes...)` for `arch`, checked against MiniAOT's calling
convention: a leading kernel-state parameter, then one parameter per non-ghost argument
whose size equals the host type's.  A mismatch here would otherwise be a silent
miscompute.  Kernels that need AMDGPU.jl's host services at run time (hostcalls for
printing or device-side allocation, relocated host addresses) are refused: a library
has no AMDGPU.jl to serve them.
"""
function hsaco(f, argtypes::Tuple, arch::AbstractString)
    job = GPUCompiler.CompilerJob(GPUCompiler.methodinstance(typeof(f), Tuple{argtypes...}), _config(arch))
    obj, entry, def, hostcalls, nreloc = GPUCompiler.compile(:obj, job) do image, meta
        ir = meta.ir
        def = only(l for l in split(string(meta.entry), '\n') if startswith(l, "define"))
        hostcalls = AMDGPU.Compiler.find_global_hostcalls(ir)
        nreloc = hasproperty(meta, :relocations) ? length(meta.relocations.records) : 0
        String(image), LLVM_name(meta.entry), String(def), hostcalls, nreloc
    end
    early = pop!(task_local_storage(), :amdgpu_early_hostcalls, Symbol[])
    isempty(hostcalls) && isempty(early) ||
        error("$(nameof(f)): the kernel needs AMDGPU hostcalls $(union(hostcalls, early))")
    nreloc == 0 || error("$(nameof(f)): the kernel needs $nreloc relocated host addresses")
    params = _llvm_params(def)
    host = [T for T in argtypes if sizeof(T) > 0]
    length(params) == length(host) + 1 ||
        error("$(nameof(f)): $(length(params)) kernel parameters for $(length(host)) arguments + state")
    sb = _param_bytes(params[1])
    sb == sizeof(GPUCompiler.kernel_state_type(job)) || error("$(nameof(f)): kernel state parameter `$(params[1])`")
    for (p, T) in zip(params[2:end], host)
        _param_bytes(p) == sizeof(T) || error("$(nameof(f)): kernel parameter `$p` is not sizeof($T) = $(sizeof(T))")
    end
    return entry, sb, String(AMDGPU.Compiler.create_executable(codeunits(obj)))
end
LLVM_name(fn) = GPUCompiler.LLVM.name(fn)

function kernel_images(archs)
    archs = archs === nothing ? [AMDGPU.HIP.gcn_arch(AMDGPU.device())] : collect(String, archs)
    isempty(archs) && throw(ArgumentError("`device_archs` is empty"))
    what = "ExaModelsCompilerAMDGPUExt; HSA code objects for $(join(archs, ", "))"
    function compile(f, args)
        built = [hsaco(f, args, a) for a in archs]
        entry, sb = built[1][1], built[1][2]
        all(b -> b[1] == entry && b[2] == sb, built) || error("$(nameof(f)): entry or state differs across architectures")
        return entry, sb, String[b[3] for b in built]
    end
    return (; what, compile)
end

ExaModelsCompiler._device_source(::Val{:amdgpu}, p::AbstractString, probe; archs = nothing) =
    _device_source_common(p, probe, archs)

end # module
