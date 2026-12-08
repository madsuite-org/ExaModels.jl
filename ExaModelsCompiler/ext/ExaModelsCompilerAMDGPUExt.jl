"""
Build-time half of `compile_library(...; device = :amdgpu)`.

Compiles the kernels of the device tier (`device_common.jl`, shared with the CUDA
extension) to LLVM bitcode with no target CPU in it, and generates the library code that
launches them through the vendored MiniAOT runtime (`src/miniaot.jl`, with the driver
layer `src/miniaot_amdgpu.jl`). The bitcode plays the role PTX plays for NVIDIA: the
library compiles it for the GPU it finds on first use, through ROCm's comgr, and caches
the code object on disk. At run time the library needs only ROCm.

The bitcode is not free of the build GPU entirely: AMDGPU.jl links ROCm's device
libraries for it, so their ISA-version and wavefront-size switches are folded for that
GPU. The math they provide is correct on every architecture; wave-level operations would
not be, and `bitcode` refuses kernels that use them.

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
Base.@propagate_inbounds _atomic_add!(a, i, v) = (AMDGPU.@atomic a[i] += v; nothing)
@inline _shared_f64() = AMDGPU.@ROCStaticLocalArray(Float64, RANK1_SPAN, false)
@inline _shared_i32() = AMDGPU.@ROCStaticLocalArray(Int32, RANK1_SPAN, false)
@inline _sync() = AMDGPU.sync_workgroup()

include("device_common.jl")

# ── bitcode emission ────────────────────────────────────────────────────────────

const API = LLVM.API

# Bitcode is read forward-compatibly only: the comgr of ROCm 6.x is LLVM 17/18 based and
# refuses records later versions introduced ("Invalid record").  Each of these is an
# optimization hint whose removal keeps the program's meaning, so it is cleared before
# the bitcode is written: instruction flags (`samesign` on icmp; `nuw`/`nusw` on
# getelementptr; `nuw`/`nsw` on trunc; `nneg` on zext and uitofp; `disjoint` on or),
# attributes (`range`, `dead_on_unwind`, `initializes`, `captures`, `dead_on_return`)
# and `!noalias.addrspace` metadata.  Names this LLVM does not know are skipped.
const _NEW_ATTRS = ("range", "dead_on_unwind", "initializes", "captures", "dead_on_return")
function _downgrade!(mod::LLVM.Module)
    kinds = filter(!iszero, [API.LLVMGetEnumAttributeKindForName(a, length(a)) for a in _NEW_ATTRS])
    md = API.LLVMGetMDKindIDInContext(LLVM.context(mod), "noalias.addrspace", length("noalias.addrspace"))
    for f in LLVM.functions(mod)
        for i in -1:length(LLVM.parameters(f)), k in kinds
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
            elseif inst isa LLVM.UIToFPInst || inst isa LLVM.ZExtInst
                API.LLVMSetNNeg(inst, false)
            elseif inst isa LLVM.OrInst
                API.LLVMSetIsDisjoint(inst, false)
            elseif inst isa LLVM.CallBase
                for i in -1:length(LLVM.arguments(inst)), k in kinds
                    API.LLVMRemoveCallSiteEnumAttribute(inst, i % UInt32, k)
                end
            end
        end
    end
    return mod
end

# Constant-expression getelementptrs (LLVM folds `gep(@lds, -1 element)` out of 1-based
# indexing into a static local array) are written with a record code LLVM 18 does not know
# and reads as `undef`.  Each one, with the casts and arithmetic around it, is rebuilt as
# instructions just before its use (for a phi, at the end of the incoming block).
_isce(v::API.LLVMValueRef) = API.LLVMIsAConstantExpr(v) != C_NULL
_has_gep(v::API.LLVMValueRef) = _isce(v) && (
    API.LLVMGetConstOpcode(v) == API.LLVMGetElementPtr ||
        any(i -> _has_gep(API.LLVMGetOperand(v, i)), 0:(API.LLVMGetNumOperands(v) - 1))
)
const _CASTS = (
    API.LLVMTrunc, API.LLVMZExt, API.LLVMSExt, API.LLVMPtrToInt, API.LLVMIntToPtr,
    API.LLVMBitCast, API.LLVMAddrSpaceCast,
)
const _BINOPS = (API.LLVMAdd, API.LLVMSub, API.LLVMMul, API.LLVMXor, API.LLVMShl, API.LLVMAnd, API.LLVMOr)
function _materialize(b::API.LLVMBuilderRef, v::API.LLVMValueRef)
    _has_gep(v) || return v
    ops = [_materialize(b, API.LLVMGetOperand(v, i)) for i in 0:(API.LLVMGetNumOperands(v) - 1)]
    op = API.LLVMGetConstOpcode(v)
    if op == API.LLVMGetElementPtr
        # the builder folds a GEP of constants straight back into a constant expression; a
        # frozen base (`freeze` of a global is the global) is an instruction, so nothing folds
        base = API.LLVMIsAConstant(ops[1]) == C_NULL ? ops[1] : API.LLVMBuildFreeze(b, ops[1], "")
        r = API.LLVMBuildGEP2(b, API.LLVMGetGEPSourceElementType(v), base, ops[2:end], length(ops) - 1, "")
        API.LLVMGEPSetNoWrapFlags(r, API.LLVMGEPGetNoWrapFlags(v))
        return r
    elseif op in _CASTS
        return API.LLVMBuildCast(b, op, ops[1], API.LLVMTypeOf(v), "")
    elseif op in _BINOPS
        return API.LLVMBuildBinOp(b, op, ops[1], ops[2], "")
    end
    error("cannot rebuild a constant expression with opcode $op as an instruction")
end
function _expand_constant_geps!(mod::LLVM.Module)
    b = API.LLVMCreateBuilderInContext(LLVM.context(mod))
    try
        insts = [inst for f in LLVM.functions(mod) for bb in LLVM.blocks(f) for inst in LLVM.instructions(bb)]
        for inst in insts
            ref = Base.unsafe_convert(API.LLVMValueRef, inst)
            for k in 0:(API.LLVMGetNumOperands(ref) - 1)
                o = API.LLVMGetOperand(ref, k)
                _has_gep(o) || continue
                if inst isa LLVM.PHIInst
                    API.LLVMPositionBuilderBefore(b, API.LLVMGetBasicBlockTerminator(API.LLVMGetIncomingBlock(ref, k)))
                else
                    API.LLVMPositionBuilderBefore(b, ref)
                end
                API.LLVMSetOperand(ref, k, _materialize(b, o))
            end
        end
    finally
        API.LLVMDisposeBuilder(b)
    end
    return mod
end

# What `_expand_constant_geps!` cannot reach (a global's initializer) is refused.
function _has_constant_gep(mod::LLVM.Module)
    seen = Set{API.LLVMValueRef}()
    function walk(v)
        v isa LLVM.ConstantExpr || return false
        ref = Base.unsafe_convert(API.LLVMValueRef, v)
        ref in seen && return false
        push!(seen, ref)
        LLVM.opcode(v) == API.LLVMGetElementPtr && return true
        return any(walk, LLVM.operands(v))
    end
    for f in LLVM.functions(mod), bb in LLVM.blocks(f), inst in LLVM.instructions(bb)
        any(walk, LLVM.operands(inst)) && return true
    end
    return any(g -> (init = LLVM.initializer(g); init !== nothing && walk(init)), LLVM.globals(mod))
end

# Wave-level operations, whose meaning depends on the wavefront size the device libraries
# were folded for (64 on the build machine's GCN GPU, 32 on RDNA).
const _WAVE_OPS = (
    "llvm.amdgcn.ballot", "llvm.amdgcn.icmp", "llvm.amdgcn.fcmp", "llvm.amdgcn.mbcnt",
    "llvm.amdgcn.wavefrontsize", "llvm.amdgcn.wave.reduce", "llvm.amdgcn.readlane",
    "llvm.amdgcn.writelane", "llvm.amdgcn.permlane", "llvm.amdgcn.ds.swizzle",
    "llvm.amdgcn.ds.permute", "llvm.amdgcn.ds.bpermute", "llvm.amdgcn.update.dpp",
    "llvm.amdgcn.mov.dpp", "llvm.amdgcn.set.inactive", "llvm.amdgcn.wwm", "llvm.amdgcn.strict.wwm",
)
_wave_ops(mod::LLVM.Module) = [
    LLVM.name(f) for f in LLVM.functions(mod)
        if any(op -> startswith(LLVM.name(f), op), _WAVE_OPS) && !isempty(LLVM.uses(f))
]

# The kernel-argument size of each parameter of `f`: a `byref` parameter's pointee, else
# the parameter's own type, as the data layout lays them out.
function _param_sizes(mod::LLVM.Module, f::LLVM.Function)
    dl = API.LLVMGetModuleDataLayout(mod)
    byref = API.LLVMGetEnumAttributeKindForName("byref", 5)
    return map(enumerate(LLVM.parameters(f))) do (i, p)
        a = API.LLVMGetEnumAttributeAtIndex(f, UInt32(i), byref)
        T = a == C_NULL ? Base.unsafe_convert(API.LLVMTypeRef, LLVM.value_type(p)) : API.LLVMGetTypeAttributeValue(a)
        Int(API.LLVMABISizeOfType(dl, T))
    end
end

# MiniAOT's comgr path, for compiling every kernel once at build time: a bitcode comgr
# cannot read, or a symbol it cannot resolve, is then a build error rather than a failure
# in the user's first run.  (It checks against the build machine's ROCm; an older ROCm at
# run time reads less, which is what `_downgrade!` is for.)
module BuildRT
    struct DriverError <: Exception
        call::Symbol
        code::Cint
    end
    check(r::Cint, call::Symbol) = (r == 0 || throw(DriverError(call, r)); nothing)
    include(joinpath(@__DIR__, "..", "src", "miniaot_amdgpu.jl"))
end

const _COMGR_OK = Ref{Union{Nothing, Bool}}(nothing)
function _check_with_comgr(f, bc::Vector{UInt8}, isa::String)
    if _COMGR_OK[] === nothing
        _COMGR_OK[] = try
            BuildRT.comgr(:amd_comgr_get_version) != C_NULL
        catch err
            @warn "ExaModelsCompiler: comgr not found on this machine; kernels are not test-compiled at build time" exception = err
            false
        end
    end
    _COMGR_OK[] || return
    try
        BuildRT.compile(bc, isa)
    catch err
        error("$(nameof(f)): comgr cannot compile the kernel's bitcode for $isa: $(sprint(showerror, err))")
    end
    return
end

"""
    bitcode(f, argtypes) -> (entry, state_bytes, bitcode)

LLVM bitcode of the kernel `f(argtypes...)`, optimized and linked against ROCm's device
libraries as AMDGPU.jl does for the build machine's GPU, then stripped of that GPU's
`target-cpu` and `target-features`, of debug information, and of what LLVM 18 cannot
read (`_downgrade!`), so comgr can generate code for other architectures from it. It is
compiled once through comgr for the build GPU before it is accepted.

Constant-expression getelementptrs, which LLVM 18 misreads, are rebuilt as instructions.

Refused: kernels with wave-level operations (their meaning depends on the wavefront size
the device libraries were folded for), with a constant-expression getelementptr left in a
global's initializer, and kernels that need AMDGPU.jl's host services at run time (hostcalls
for printing or device-side allocation, relocated host addresses): a library has no
AMDGPU.jl to serve them.

Checked against MiniAOT's calling convention: a leading kernel-state parameter, then one
parameter per non-ghost argument whose size equals the host type's; a mismatch would
otherwise be a silent miscompute.
"""
function bitcode(f, argtypes::Tuple)
    dev = AMDGPU.device()
    cfg = AMDGPU.Compiler.compiler_config(dev)
    job = GPUCompiler.CompilerJob(GPUCompiler.methodinstance(typeof(f), Tuple{argtypes...}), cfg)
    # hostcalls AMDGPU.jl records for this task while linking: clear what an earlier
    # (failed) compile may have left, and take this kernel's after
    pop!(task_local_storage(), :amdgpu_early_hostcalls, nothing)
    early = Symbol[]
    entry, sizes, bc, hostcalls, relocs, waveops, cgep = try
        GPUCompiler.JuliaContext() do ctx
            ir, meta = GPUCompiler.compile(:llvm, job)
            LLVM.strip_debuginfo!(ir)
            _expand_constant_geps!(ir)
            _downgrade!(ir)
            for fn in LLVM.functions(ir)
                attrs = LLVM.function_attributes(fn)
                for a in collect(attrs)
                    a isa LLVM.StringAttribute && LLVM.kind(a) in ("target-cpu", "target-features") &&
                        delete!(attrs, a)
                end
            end
            bc = convert(Vector{UInt8}, convert(LLVM.MemoryBuffer, ir))
            (
                LLVM.name(meta.entry), _param_sizes(ir, meta.entry), bc,
                AMDGPU.Compiler.find_global_hostcalls(ir), [string(r) for r in meta.relocations.records],
                _wave_ops(ir), _has_constant_gep(ir),
            )
        end
    finally
        early = pop!(task_local_storage(), :amdgpu_early_hostcalls, Symbol[])
    end
    isempty(hostcalls) && isempty(early) ||
        error("$(nameof(f)): the kernel needs AMDGPU hostcalls $(union(hostcalls, early))")
    isempty(relocs) || error("$(nameof(f)): the kernel needs relocated host addresses: $(join(relocs, "; "))")
    isempty(waveops) || error("$(nameof(f)): the kernel uses wave-level operations $(join(waveops, ", "))")
    cgep && error("$(nameof(f)): the kernel has a constant-expression getelementptr")
    host = [T for T in argtypes if sizeof(T) > 0]
    length(sizes) == length(host) + 1 ||
        error("$(nameof(f)): $(length(sizes)) kernel parameters for $(length(host)) arguments + state")
    sb = sizes[1]
    sb == sizeof(GPUCompiler.kernel_state_type(job)) || error("$(nameof(f)): kernel state parameter of $sb bytes")
    for (k, (n, T)) in enumerate(zip(sizes[2:end], host))
        n == sizeof(T) || error("$(nameof(f)): kernel parameter $(k + 1) has $n bytes, not sizeof($T) = $(sizeof(T))")
    end
    _check_with_comgr(f, bc, AMDGPU.HIP.gcn_arch(dev))
    return entry, sb, bc
end

kernel_images() = (; what = "ExaModelsCompilerAMDGPUExt; LLVM bitcode, compiled for the GPU on first use", compile = bitcode)

ExaModelsCompiler._device_source(::Val{:amdgpu}, p::AbstractString, probe) = _device_source_common(p, probe)

end # module
