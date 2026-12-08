# MiniAOT's driver layer for `device = :amdgpu`: ROCm's HIP runtime (libamdhip64) and
# code-object manager (libamd_comgr) only.  Included into `module MiniAOT` as
# `miniaot_driver.jl`.
#
# A kernel's image is LLVM bitcode with no GPU architecture in it, the role PTX plays
# for NVIDIA.  On first use it is compiled for the GPU found at run time (comgr codegen,
# then link to a code object), and the code object is cached on disk, keyed by the
# bitcode, the GPU architecture and the comgr version, so later processes load it
# directly.  The cache directory is `$EXAMODELS_KERNEL_CACHE`, else
# `$XDG_CACHE_HOME/examodels/amdgpu`, else `~/.cache/examodels/amdgpu`; set
# `EXAMODELS_KERNEL_CACHE` to an empty string to compile in every process instead.
# `EXAMODELS_AMDGPU_ISA` names the architecture to compile for instead of the detected one.
#
# ROCm registers its library directory with the dynamic loader, so the unversioned
# names resolve to the installed ROCm.

const libhip = "libamdhip64.so"
const libcomgr = "libamd_comgr.so"

const READY = Ref(false)

# Device 0, through its primary context: the context AMDGPU.jl and the HIP runtime
# use, so device pointers from the caller are valid here.  The current device is per
# thread, so a caller on another thread is pointed at device 0 again.
function init()
    if !READY[]
        check(ccall((:hipInit, libhip), Cint, (Cuint,), 0), :hipInit)
        READY[] = true
    end
    dev = Ref{Cint}(-1)
    check(ccall((:hipGetDevice, libhip), Cint, (Ptr{Cint},), dev), :hipGetDevice)
    dev[] == 0 || check(ccall((:hipSetDevice, libhip), Cint, (Cint,), 0), :hipSetDevice)
    return nothing
end

function _alloc(nbytes::Integer)
    p = Ref{UInt64}(0)
    check(ccall((:hipMalloc, libhip), Cint, (Ptr{UInt64}, Csize_t), p, nbytes), :hipMalloc)
    return p[]
end
_free(p::UInt64) = (ccall((:hipFree, libhip), Cint, (UInt64,), p); nothing)
_htod(d::UInt64, s::Ptr, nbytes::Integer) =
    check(ccall((:hipMemcpyHtoD, libhip), Cint, (UInt64, Ptr{Cvoid}, Csize_t), d, s, nbytes), :hipMemcpyHtoD)
_dtoh(d::Ptr, s::UInt64, nbytes::Integer) =
    check(ccall((:hipMemcpyDtoH, libhip), Cint, (Ptr{Cvoid}, UInt64, Csize_t), d, s, nbytes), :hipMemcpyDtoH)
_dtod(d::UInt64, s::UInt64, nbytes::Integer) =
    check(ccall((:hipMemcpyDtoD, libhip), Cint, (UInt64, UInt64, Csize_t), d, s, nbytes), :hipMemcpyDtoD)
_memset0(p::UInt64, nbytes::Integer) =
    check(ccall((:hipMemsetD8, libhip), Cint, (UInt64, UInt8, Csize_t), p, 0x00, nbytes), :hipMemsetD8)

_launch(f::Ptr{Cvoid}, blocks::Int, threads::Int, params::Vector{Ptr{Cvoid}}) = check(
    ccall(
        (:hipModuleLaunchKernel, libhip), Cint,
        (
            Ptr{Cvoid}, Cuint, Cuint, Cuint, Cuint, Cuint, Cuint, Cuint, Ptr{Cvoid},
            Ptr{Ptr{Cvoid}}, Ptr{Ptr{Cvoid}},
        ),
        f, Cuint(blocks), 1, 1, Cuint(threads), 1, 1, 0, C_NULL, params, C_NULL
    ), :hipModuleLaunchKernel
)

synchronize() = (init(); check(ccall((:hipDeviceSynchronize, libhip), Cint, ()), :hipDeviceSynchronize))

# ── the GPU's architecture ──────────────────────────────────────────────────────

# `gcnArchName` of device 0, e.g. "gfx906:sramecc+:xnack-", read from the properties
# struct of the versioned entry point `hipGetDevicePropertiesR0600`, whose layout is fixed
# (the field is at byte 1160 of 1472; the buffer is padded).
# `EXAMODELS_AMDGPU_ISA` overrides it, e.g. to match `HSA_OVERRIDE_GFX_VERSION`.
const ARCH = Ref("")
function arch()
    isempty(ARCH[]) || return ARCH[]
    o = get(ENV, "EXAMODELS_AMDGPU_ISA", "")
    isempty(o) || return (ARCH[] = o)
    init()
    buf = zeros(UInt8, 4096)
    check(
        ccall((:hipGetDevicePropertiesR0600, libhip), Cint, (Ptr{UInt8}, Cint), buf, 0),
        :hipGetDevicePropertiesR0600
    )
    n = findfirst(iszero, view(buf, 1161:1416))
    a = n === nothing ? "" : String(buf[1161:(1160 + n - 1)])
    startswith(a, "gfx") || error("MiniAOT: unexpected GPU architecture name \"$a\"")
    ARCH[] = a
    return a
end

# ── comgr: bitcode to a code object ─────────────────────────────────────────────

const AMD_COMGR_DATA_KIND_LOG = Cint(0x5)
const AMD_COMGR_DATA_KIND_BC = Cint(0x6)
const AMD_COMGR_DATA_KIND_EXECUTABLE = Cint(0x8)
const AMD_COMGR_ACTION_CODEGEN_BC_TO_RELOCATABLE = Cint(0x6)
const AMD_COMGR_ACTION_LINK_RELOCATABLE_TO_EXECUTABLE = Cint(0x9)

ccheck(r::Cint, call::Symbol) = (r == 0 || error("MiniAOT: comgr $call failed with status $r"); nothing)

function comgr_version()
    major, minor = Ref{Csize_t}(0), Ref{Csize_t}(0)
    ccall((:amd_comgr_get_version, libcomgr), Cvoid, (Ptr{Csize_t}, Ptr{Csize_t}), major, minor)
    return "$(major[]).$(minor[])"
end

# the first data object of `kind` in a data set, as bytes (empty when there is none)
function _comgr_bytes(set::UInt64, kind::Cint)
    n = Ref{Csize_t}(0)
    ccall((:amd_comgr_action_data_count, libcomgr), Cint, (UInt64, Cint, Ptr{Csize_t}), set, kind, n)
    n[] == 0 && return UInt8[]
    d = Ref{UInt64}(0)
    ccheck(
        ccall((:amd_comgr_action_data_get_data, libcomgr), Cint, (UInt64, Cint, Csize_t, Ptr{UInt64}), set, kind, 0, d),
        :action_data_get_data
    )
    sz = Ref{Csize_t}(0)
    ccheck(ccall((:amd_comgr_get_data, libcomgr), Cint, (UInt64, Ptr{Csize_t}, Ptr{UInt8}), d[], sz, C_NULL), :get_data)
    b = zeros(UInt8, sz[])
    ccheck(ccall((:amd_comgr_get_data, libcomgr), Cint, (UInt64, Ptr{Csize_t}, Ptr{UInt8}), d[], sz, b), :get_data)
    ccall((:amd_comgr_release_data, libcomgr), Cint, (UInt64,), d[])
    return b
end

"""
    compile(bitcode, isa) -> code object

Codegen `bitcode` for `isa` (a `gcnArchName` such as "gfx906:sramecc+:xnack-") and
link it into an executable code object, through comgr.
"""
function compile(bc::Vector{UInt8}, isa::String)
    data = Ref{UInt64}(0)
    sets = [Ref{UInt64}(0) for _ in 1:3]
    info = Ref{UInt64}(0)
    ccheck(ccall((:amd_comgr_create_data, libcomgr), Cint, (Cint, Ptr{UInt64}), AMD_COMGR_DATA_KIND_BC, data), :create_data)
    try
        GC.@preserve bc ccheck(
            ccall((:amd_comgr_set_data, libcomgr), Cint, (UInt64, Csize_t, Ptr{UInt8}), data[], length(bc), bc),
            :set_data
        )
        ccheck(ccall((:amd_comgr_set_data_name, libcomgr), Cint, (UInt64, Cstring), data[], "kernel.bc"), :set_data_name)
        for s in sets
            ccheck(ccall((:amd_comgr_create_data_set, libcomgr), Cint, (Ptr{UInt64},), s), :create_data_set)
        end
        ccheck(ccall((:amd_comgr_data_set_add, libcomgr), Cint, (UInt64, UInt64), sets[1][], data[]), :data_set_add)
        ccheck(ccall((:amd_comgr_create_action_info, libcomgr), Cint, (Ptr{UInt64},), info), :create_action_info)
        ccheck(
            ccall((:amd_comgr_action_info_set_isa_name, libcomgr), Cint, (UInt64, Cstring), info[], "amdgcn-amd-amdhsa--" * isa),
            :action_info_set_isa_name
        )
        ccheck(ccall((:amd_comgr_action_info_set_logging, libcomgr), Cint, (UInt64, Bool), info[], true), :set_logging)
        for (step, action) in (
                (1, AMD_COMGR_ACTION_CODEGEN_BC_TO_RELOCATABLE), (2, AMD_COMGR_ACTION_LINK_RELOCATABLE_TO_EXECUTABLE),
            )
            r = ccall(
                (:amd_comgr_do_action, libcomgr), Cint, (Cint, UInt64, UInt64, UInt64),
                action, info[], sets[step][], sets[step + 1][]
            )
            r == 0 || error(
                "MiniAOT: comgr could not compile a kernel for $isa (status $r):\n" *
                    String(_comgr_bytes(sets[step + 1][], AMD_COMGR_DATA_KIND_LOG))
            )
        end
        obj = _comgr_bytes(sets[3][], AMD_COMGR_DATA_KIND_EXECUTABLE)
        isempty(obj) && error("MiniAOT: comgr produced no code object for $isa")
        return obj
    finally
        info[] == 0 || ccall((:amd_comgr_destroy_action_info, libcomgr), Cint, (UInt64,), info[])
        for s in sets
            s[] == 0 || ccall((:amd_comgr_destroy_data_set, libcomgr), Cint, (UInt64,), s[])
        end
        ccall((:amd_comgr_release_data, libcomgr), Cint, (UInt64,), data[])
    end
end

# ── the on-disk cache ───────────────────────────────────────────────────────────

function cachedir()
    d = get(ENV, "EXAMODELS_KERNEL_CACHE", nothing)
    d === nothing || return d
    base = get(ENV, "XDG_CACHE_HOME", "")
    isempty(base) && (base = joinpath(get(ENV, "HOME", ""), ".cache"))
    return joinpath(base, "examodels", "amdgpu")
end

# FNV-1a: stable across Julia versions and processes, unlike `hash`
function _fnv(h::UInt64, bytes::AbstractVector{UInt8})
    for b in bytes
        h = (h ⊻ b) * 0x00000100000001b3
    end
    return h
end
function cachekey(bc::Vector{UInt8}, isa::String)
    h = _fnv(0xcbf29ce484222325, bc)
    h = _fnv(h, codeunits(isa * "\0" * comgr_version()))
    return string(h; base = 16, pad = 16)
end

# The code object of `bc` for this GPU: from the cache, else compiled and stored.  A cache
# that cannot be read or written is skipped, never fatal.
function codeobject(bc::Vector{UInt8}; fresh::Bool = false)
    isa = arch()
    dir = cachedir()
    isempty(dir) && return compile(bc, isa)
    path = joinpath(dir, cachekey(bc, isa) * ".hsaco")
    if !fresh && isfile(path)
        obj = try
            read(path)
        catch
            UInt8[]
        end
        isempty(obj) || return obj
    end
    obj = compile(bc, isa)
    try
        mkpath(dir)
        tmp = path * ".tmp" * string(getpid())
        write(tmp, obj)
        Base.Filesystem.rename(tmp, path)     # atomic: a concurrent reader sees all or nothing
    catch
    end
    return obj
end

function _load(obj::Vector{UInt8}, entry::String)
    mod = Ref{Ptr{Cvoid}}(C_NULL)
    r = GC.@preserve obj ccall((:hipModuleLoadData, libhip), Cint, (Ptr{Ptr{Cvoid}}, Ptr{UInt8}), mod, obj)
    r == 0 || return r, C_NULL
    fn = Ref{Ptr{Cvoid}}(C_NULL)
    check(
        ccall((:hipModuleGetFunction, libhip), Cint, (Ptr{Ptr{Cvoid}}, Ptr{Cvoid}, Cstring), fn, mod[], entry),
        :hipModuleGetFunction
    )
    return Cint(0), fn[]
end

function _function(image::Vector{UInt8}, entry::String)
    r, f = _load(codeobject(image), entry)
    r == 0 && return f
    # a cached code object the runtime refuses (damaged, or from another ROCm): rebuild it
    r, f = _load(codeobject(image; fresh = true), entry)
    check(r, :hipModuleLoadData)
    return f
end
