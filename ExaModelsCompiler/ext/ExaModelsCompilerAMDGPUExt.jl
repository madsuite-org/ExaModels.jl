"""
Build-time half of `compile_library(...; device = :amdgpu)`.

Compiles the kernels of the device tier (`device_common.jl`, shared with the CUDA
extension) to LLVM bitcode with no GPU architecture in it, and generates the library
code that launches them through the vendored MiniAOT runtime (`src/miniaot.jl`, with the
driver layer `src/miniaot_amdgpu.jl`). The bitcode plays the role PTX plays for NVIDIA:
the library compiles it for the GPU it finds on first use, through ROCm's comgr, and
caches the code object on disk. At run time the library needs only ROCm.

AMDGPU.jl is used here only, and only at build time: `AMDGPU.Compiler.compiler_config`
and `find_global_hostcalls` are the internals touched, so an AMDGPU.jl change can break
a build loudly but never a compiled library.
"""
module ExaModelsCompilerAMDGPUExt

using ExaModelsCompiler, ExaModels
using AMDGPU
import GPUCompiler
using GPUCompiler: LLVM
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

# ── bitcode emission ────────────────────────────────────────────────────────────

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

# Bitcode is read forward-compatibly only: the comgr of ROCm 6.x is LLVM 17/18 based and
# refuses records LLVM 19 and 20 introduced ("Invalid record").  Each of these is an
# optimization hint whose removal keeps the program's meaning, so it is cleared before
# the bitcode is written: instruction flags (`samesign` on icmp, `nuw`/`nusw` on
# getelementptr, `nuw`/`nsw` on trunc, `nneg` on uitofp), attributes (`range`,
# `dead_on_unwind`, `initializes`) and `!noalias.addrspace` metadata.
const API = LLVM.API
const _NEW_ATTRS = ("range", "dead_on_unwind", "initializes")
function _downgrade!(mod::LLVM.Module)
    kinds = filter(!iszero, [API.LLVMGetEnumAttributeKindForName(a, length(a)) for a in _NEW_ATTRS])
    md = API.LLVMGetMDKindIDInContext(LLVM.context(mod), "noalias.addrspace", length("noalias.addrspace"))
    for f in LLVM.functions(mod)
        n = length(LLVM.parameters(f))
        for i in -1:n, k in kinds
            API.LLVMRemoveEnumAttributeAtIndex(f, i % UInt32, k)
        end
        for bb in LLVM.blocks(f), inst in LLVM.instructions(bb)
            API.LLVMSetMetadata(inst, md, C_NULL)
            if inst isa LLVM.GetElementPtrInst
                API.LLVMGEPSetNoWrapFlags(inst, API.LLVMGEPGetNoWrapFlags(inst) & API.LLVMGEPFlagInBounds)
            elseif inst isa LLVM.ICmpInst
                API.LLVMSetICmpSameSign(inst, false)
            elseif inst isa LLVM.TruncInst
                API.LLVMSetNUW(inst, false); API.LLVMSetNSW(inst, false)
            elseif inst isa LLVM.UIToFPInst
                API.LLVMSetNNeg(inst, false)
            elseif inst isa LLVM.CallBase
                for i in -1:(length(LLVM.arguments(inst))), k in kinds
                    API.LLVMRemoveCallSiteEnumAttribute(inst, i % UInt32, k)
                end
            end
        end
    end
    return mod
end

"""
    bitcode(f, argtypes) -> (entry, state_bytes, bitcode)

LLVM bitcode of the kernel `f(argtypes...)`, optimized and linked against ROCm's device
libraries as AMDGPU.jl does for the build machine's GPU, then stripped of that GPU's
`target-cpu` and `target-features`, of debug information, and of what LLVM 18 cannot
read (`_downgrade!`), so comgr can generate code for any architecture from it.

Checked against MiniAOT's calling convention: a leading kernel-state parameter, then one
parameter per non-ghost argument whose size equals the host type's; a mismatch would
otherwise be a silent miscompute.  Kernels that need
AMDGPU.jl's host services at run time (hostcalls for printing or device-side allocation,
relocated host addresses) are refused: a library has no AMDGPU.jl to serve them.
"""
function bitcode(f, argtypes::Tuple)
    cfg = AMDGPU.Compiler.compiler_config(AMDGPU.device())
    job = GPUCompiler.CompilerJob(GPUCompiler.methodinstance(typeof(f), Tuple{argtypes...}), cfg)
    entry, def, bc, hostcalls, nreloc = GPUCompiler.JuliaContext() do ctx
        ir, meta = GPUCompiler.compile(:llvm, job)
        LLVM.strip_debuginfo!(ir)
        _downgrade!(ir)
        for fn in LLVM.functions(ir)
            attrs = LLVM.function_attributes(fn)
            for a in collect(attrs)
                a isa LLVM.StringAttribute && LLVM.kind(a) in ("target-cpu", "target-features") &&
                    delete!(attrs, a)
            end
        end
        def = only(l for l in split(string(meta.entry), '\n') if startswith(l, "define"))
        nreloc = hasproperty(meta, :relocations) ? [string(r) for r in meta.relocations.records] : String[]
        bc = convert(Vector{UInt8}, convert(LLVM.MemoryBuffer, ir))
        LLVM.name(meta.entry), String(def), bc, AMDGPU.Compiler.find_global_hostcalls(ir), nreloc
    end
    early = pop!(task_local_storage(), :amdgpu_early_hostcalls, Symbol[])
    isempty(hostcalls) && isempty(early) ||
        error("$(nameof(f)): the kernel needs AMDGPU hostcalls $(union(hostcalls, early))")
    isempty(nreloc) || error("$(nameof(f)): the kernel needs relocated host addresses: $(join(nreloc, "; "))")
    params = _llvm_params(def)
    host = [T for T in argtypes if sizeof(T) > 0]
    length(params) == length(host) + 1 ||
        error("$(nameof(f)): $(length(params)) kernel parameters for $(length(host)) arguments + state")
    sb = _param_bytes(params[1])
    sb == sizeof(GPUCompiler.kernel_state_type(job)) || error("$(nameof(f)): kernel state parameter `$(params[1])`")
    for (p, T) in zip(params[2:end], host)
        _param_bytes(p) == sizeof(T) || error("$(nameof(f)): kernel parameter `$p` is not sizeof($T) = $(sizeof(T))")
    end
    return entry, sb, bc
end

kernel_images() = (; what = "ExaModelsCompilerAMDGPUExt; LLVM bitcode, compiled for the GPU on first use", compile = bitcode)

ExaModelsCompiler._device_source(::Val{:amdgpu}, p::AbstractString, probe) = _device_source_common(p, probe)

end # module
