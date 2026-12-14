# MiniAOT's driver layer for `device = :oneapi`: the Level Zero loader (libze_loader)
# only.  Included into `module MiniAOT` as `miniaot_driver.jl`.
#
# A kernel's image is SPIR-V, the role PTX plays for NVIDIA: the driver compiles it for
# the GPU when the module is created (Intel's driver keeps its own on-disk cache of the
# result).  The library uses the first GPU of the first driver that has one, through a
# context of its own; device pointers from another context on that device (oneAPI.jl's)
# work in it with Intel's driver, which shares one address space across contexts.
# Calls are synchronous: everything goes through one synchronous immediate command list.

const libze = "libze_loader.so.1"

struct ZeContextDesc
    stype::UInt32
    pNext::Ptr{Cvoid}
    flags::UInt32
end
struct ZeCommandQueueDesc
    stype::UInt32
    pNext::Ptr{Cvoid}
    ordinal::UInt32
    index::UInt32
    flags::UInt32
    mode::UInt32
    priority::UInt32
end
struct ZeDeviceMemAllocDesc
    stype::UInt32
    pNext::Ptr{Cvoid}
    flags::UInt32
    ordinal::UInt32
end
struct ZeModuleDesc
    stype::UInt32
    pNext::Ptr{Cvoid}
    format::UInt32
    inputSize::Csize_t
    pInputModule::Ptr{UInt8}
    pBuildFlags::Ptr{UInt8}
    pConstants::Ptr{Cvoid}
end
struct ZeKernelDesc
    stype::UInt32
    pNext::Ptr{Cvoid}
    flags::UInt32
    pKernelName::Ptr{UInt8}
end
struct ZeQueueGroupProperties
    stype::UInt32
    pNext::Ptr{Cvoid}
    flags::UInt32
    maxMemoryFillPatternSize::Csize_t
    numQueues::UInt32
end
struct ZeGroupCount
    x::UInt32
    y::UInt32
    z::UInt32
end

const ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES = UInt32(3)
const ZE_STRUCTURE_TYPE_COMMAND_QUEUE_GROUP_PROPERTIES = UInt32(6)
const ZE_STRUCTURE_TYPE_CONTEXT_DESC = UInt32(13)
const ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC = UInt32(14)
const ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC = UInt32(21)
const ZE_STRUCTURE_TYPE_MODULE_DESC = UInt32(27)
const ZE_STRUCTURE_TYPE_KERNEL_DESC = UInt32(29)
const ZE_DEVICE_TYPE_GPU = UInt32(1)
const ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE = UInt32(1)
const ZE_COMMAND_QUEUE_MODE_SYNCHRONOUS = UInt32(1)
const ZE_MODULE_FORMAT_IL_SPIRV = UInt32(0)
const ZE_INIT_FLAG_GPU_ONLY = UInt32(1)

const CTX = Ref{Ptr{Cvoid}}(C_NULL)
const DEV = Ref{Ptr{Cvoid}}(C_NULL)
const LIST = Ref{Ptr{Cvoid}}(C_NULL)
const INITLOCK = ReentrantLock()
const LAUNCHLOCK = ReentrantLock()    # a kernel's arguments are state on the kernel object

function _handles(f::F) where {F}
    n = Ref{UInt32}(0)
    check(f(n, C_NULL), :zeGet)
    h = Vector{Ptr{Cvoid}}(undef, n[])
    n[] == 0 || check(f(n, pointer(h)), :zeGet)
    return h
end

# the first GPU of the first driver that has one
function _gpu()
    drivers = _handles((n, p) -> ccall((:zeDriverGet, libze), Cint, (Ptr{UInt32}, Ptr{Ptr{Cvoid}}), n, p))
    for drv in drivers
        devs = _handles((n, p) -> ccall((:zeDeviceGet, libze), Cint, (Ptr{Cvoid}, Ptr{UInt32}, Ptr{Ptr{Cvoid}}), drv, n, p))
        for dev in devs
            props = zeros(UInt8, 1024)        # ze_device_properties_t, padded
            GC.@preserve props begin
                unsafe_store!(Ptr{UInt32}(pointer(props)), ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES)
                check(ccall((:zeDeviceGetProperties, libze), Cint, (Ptr{Cvoid}, Ptr{UInt8}), dev, props), :zeDeviceGetProperties)
                type = unsafe_load(Ptr{UInt32}(pointer(props) + 16))   # after stype and pNext
            end
            type == ZE_DEVICE_TYPE_GPU && return drv, dev
        end
    end
    error("MiniAOT: no Level Zero GPU found")
end

# the ordinal of the device's first compute queue group
function _compute_ordinal(dev::Ptr{Cvoid})
    n = Ref{UInt32}(0)
    check(
        ccall((:zeDeviceGetCommandQueueGroupProperties, libze), Cint, (Ptr{Cvoid}, Ptr{UInt32}, Ptr{Cvoid}), dev, n, C_NULL),
        :zeDeviceGetCommandQueueGroupProperties
    )
    groups = [ZeQueueGroupProperties(ZE_STRUCTURE_TYPE_COMMAND_QUEUE_GROUP_PROPERTIES, C_NULL, 0, 0, 0) for _ in 1:n[]]
    check(
        ccall(
            (:zeDeviceGetCommandQueueGroupProperties, libze), Cint, (Ptr{Cvoid}, Ptr{UInt32}, Ptr{ZeQueueGroupProperties}),
            dev, n, groups
        ), :zeDeviceGetCommandQueueGroupProperties
    )
    k = findfirst(g -> g.flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE != 0, groups)
    k === nothing && error("MiniAOT: the GPU has no compute queue")
    return UInt32(k - 1)
end

function init()
    LIST[] == C_NULL || return nothing
    lock(INITLOCK) do
        LIST[] == C_NULL || return
        check(ccall((:zeInit, libze), Cint, (UInt32,), ZE_INIT_FLAG_GPU_ONLY), :zeInit)
        drv, dev = _gpu()
        ctx = Ref{Ptr{Cvoid}}(C_NULL)
        check(
            ccall(
                (:zeContextCreate, libze), Cint, (Ptr{Cvoid}, Ref{ZeContextDesc}, Ptr{Ptr{Cvoid}}),
                drv, ZeContextDesc(ZE_STRUCTURE_TYPE_CONTEXT_DESC, C_NULL, 0), ctx
            ), :zeContextCreate
        )
        q = ZeCommandQueueDesc(
            ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC, C_NULL, _compute_ordinal(dev), 0, 0,
            ZE_COMMAND_QUEUE_MODE_SYNCHRONOUS, 0
        )
        list = Ref{Ptr{Cvoid}}(C_NULL)
        check(
            ccall(
                (:zeCommandListCreateImmediate, libze), Cint, (Ptr{Cvoid}, Ptr{Cvoid}, Ref{ZeCommandQueueDesc}, Ptr{Ptr{Cvoid}}),
                ctx[], dev, q, list
            ), :zeCommandListCreateImmediate
        )
        CTX[] = ctx[]; DEV[] = dev; LIST[] = list[]
    end
    return nothing
end

function _alloc(nbytes::Integer)
    p = Ref{Ptr{Cvoid}}(C_NULL)
    check(
        ccall(
            (:zeMemAllocDevice, libze), Cint, (Ptr{Cvoid}, Ref{ZeDeviceMemAllocDesc}, Csize_t, Csize_t, Ptr{Cvoid}, Ptr{Ptr{Cvoid}}),
            CTX[], ZeDeviceMemAllocDesc(ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC, C_NULL, 0, 0), nbytes, 64, DEV[], p
        ), :zeMemAllocDevice
    )
    return UInt64(UInt(p[]))
end
_free(p::UInt64) = (ccall((:zeMemFree, libze), Cint, (Ptr{Cvoid}, UInt64), CTX[], p); nothing)

_copy(d::UInt64, s::UInt64, nbytes::Integer, call::Symbol) = check(
    ccall(
        (:zeCommandListAppendMemoryCopy, libze), Cint,
        (Ptr{Cvoid}, UInt64, UInt64, Csize_t, Ptr{Cvoid}, UInt32, Ptr{Cvoid}),
        LIST[], d, s, nbytes, C_NULL, 0, C_NULL
    ), call
)
_htod(d::UInt64, s::Ptr, nbytes::Integer) = _copy(d, UInt64(UInt(s)), nbytes, :zeMemcpyHtoD)
_dtoh(d::Ptr, s::UInt64, nbytes::Integer) = _copy(UInt64(UInt(d)), s, nbytes, :zeMemcpyDtoH)
_dtod(d::UInt64, s::UInt64, nbytes::Integer) = _copy(d, s, nbytes, :zeMemcpyDtoD)
function _memset0(p::UInt64, nbytes::Integer)
    zero = Ref(0x00)
    check(
        ccall(
            (:zeCommandListAppendMemoryFill, libze), Cint,
            (Ptr{Cvoid}, UInt64, Ref{UInt8}, Csize_t, Csize_t, Ptr{Cvoid}, UInt32, Ptr{Cvoid}),
            LIST[], p, zero, 1, nbytes, C_NULL, 0, C_NULL
        ), :zeCommandListAppendMemoryFill
    )
    return nothing
end

function _buildlog(log::Ptr{Cvoid})
    log == C_NULL && return ""
    n = Ref{Csize_t}(0)
    ccall((:zeModuleBuildLogGetString, libze), Cint, (Ptr{Cvoid}, Ptr{Csize_t}, Ptr{UInt8}), log, n, C_NULL)
    b = zeros(UInt8, n[])
    ccall((:zeModuleBuildLogGetString, libze), Cint, (Ptr{Cvoid}, Ptr{Csize_t}, Ptr{UInt8}), log, n, b)
    ccall((:zeModuleBuildLogDestroy, libze), Cint, (Ptr{Cvoid},), log)
    return String(b[1:max(0, end - 1)])
end

function _function(image::Vector{UInt8}, entry::String)
    flags = UInt8[0x00]
    mod = Ref{Ptr{Cvoid}}(C_NULL)
    log = Ref{Ptr{Cvoid}}(C_NULL)
    r = GC.@preserve image flags ccall(
        (:zeModuleCreate, libze), Cint, (Ptr{Cvoid}, Ptr{Cvoid}, Ref{ZeModuleDesc}, Ptr{Ptr{Cvoid}}, Ptr{Ptr{Cvoid}}),
        CTX[], DEV[],
        ZeModuleDesc(ZE_STRUCTURE_TYPE_MODULE_DESC, C_NULL, ZE_MODULE_FORMAT_IL_SPIRV, length(image), pointer(image), pointer(flags), C_NULL),
        mod, log
    )
    msg = _buildlog(log[])
    r == 0 || error("MiniAOT: Level Zero could not build a kernel module (status $r):\n" * msg)
    k = Ref{Ptr{Cvoid}}(C_NULL)
    GC.@preserve entry check(
        ccall(
            (:zeKernelCreate, libze), Cint, (Ptr{Cvoid}, Ref{ZeKernelDesc}, Ptr{Ptr{Cvoid}}),
            mod[], ZeKernelDesc(ZE_STRUCTURE_TYPE_KERNEL_DESC, C_NULL, 0, pointer(entry)), k
        ), :zeKernelCreate
    )
    return k[]
end

function _launch(f::Ptr{Cvoid}, blocks::Int, threads::Int, params::Vector{Ptr{Cvoid}}, sizes::Vector{Csize_t})
    lock(LAUNCHLOCK) do
        for i in eachindex(params)
            check(
                ccall((:zeKernelSetArgumentValue, libze), Cint, (Ptr{Cvoid}, UInt32, Csize_t, Ptr{Cvoid}), f, i - 1, sizes[i], params[i]),
                :zeKernelSetArgumentValue
            )
        end
        check(ccall((:zeKernelSetGroupSize, libze), Cint, (Ptr{Cvoid}, UInt32, UInt32, UInt32), f, threads, 1, 1), :zeKernelSetGroupSize)
        check(
            ccall(
                (:zeCommandListAppendLaunchKernel, libze), Cint,
                (Ptr{Cvoid}, Ptr{Cvoid}, Ref{ZeGroupCount}, Ptr{Cvoid}, UInt32, Ptr{Cvoid}),
                LIST[], f, ZeGroupCount(blocks, 1, 1), C_NULL, 0, C_NULL
            ), :zeCommandListAppendLaunchKernel
        )
    end
    return nothing
end

synchronize() = (init(); check(ccall((:zeCommandListHostSynchronize, libze), Cint, (Ptr{Cvoid}, UInt64), LIST[], typemax(UInt64)), :zeCommandListHostSynchronize))
