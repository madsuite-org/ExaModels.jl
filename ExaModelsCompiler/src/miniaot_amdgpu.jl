# MiniAOT's driver layer for `device = :amdgpu`: ROCm's HIP runtime (libamdhip64) and
# code-object manager (libamd_comgr) only.  Included into `module MiniAOT` as
# `miniaot_driver.jl`.
#
# A kernel's image is LLVM bitcode with no target CPU in it, the role PTX plays for
# NVIDIA.  On first use it is compiled for the GPU found at run time (comgr codegen at
# -O3, then link to a code object), and the code object is cached on disk, keyed by the
# bitcode, the GPU architecture and the comgr version, so later processes load it
# directly.  The cache directory is `$EXAMODELS_KERNEL_CACHE`, else
# `$XDG_CACHE_HOME/examodels/amdgpu`, else `~/.cache/examodels/amdgpu`; set
# `EXAMODELS_KERNEL_CACHE` to an empty string to compile in every process instead.
# `EXAMODELS_AMDGPU_ISA` names the architecture to compile for instead of the detected one.
#
# The libraries are found by their versioned names (ROCm 7, then 6) and the unversioned
# one, first in `$ROCM_PATH/lib`, then on the loader's path, then in `/opt/rocm/lib`.

const Libdl = Base.Libc.Libdl

function _rocmlib(names::Vector{String})
    dirs = String[]
    r = get(ENV, "ROCM_PATH", "")
    isempty(r) || push!(dirs, joinpath(r, "lib"))
    push!(dirs, "")
    push!(dirs, "/opt/rocm/lib")
    for d in dirs, n in names
        h = Libdl.dlopen(isempty(d) ? n : joinpath(d, n), Libdl.RTLD_LAZY | Libdl.RTLD_GLOBAL; throw_error = false)
        h === nothing || return h
    end
    error("MiniAOT: cannot load $(first(names)); is ROCm installed (set ROCM_PATH)?")
end
const HIP = Ref{Ptr{Cvoid}}(C_NULL)
const COMGR = Ref{Ptr{Cvoid}}(C_NULL)
const SYMS = Dict{Symbol, Ptr{Cvoid}}()
const SYMLOCK = ReentrantLock()
# the address of a HIP or comgr entry point, resolved once (callbacks may come in on
# several threads, hence the lock)
function _sym(r::Ref{Ptr{Cvoid}}, names::Vector{String}, s::Symbol)
    return lock(SYMLOCK) do
        get!(SYMS, s) do
            r[] == C_NULL && (r[] = _rocmlib(names))
            Libdl.dlsym(r[], s)
        end
    end
end
hip(s::Symbol) = _sym(HIP, ["libamdhip64.so.7", "libamdhip64.so.6", "libamdhip64.so"], s)
comgr(s::Symbol) = _sym(COMGR, ["libamd_comgr.so.3", "libamd_comgr.so.2", "libamd_comgr.so"], s)

const READY = Ref(false)

# Device 0, through its primary context: the context AMDGPU.jl and the HIP runtime use,
# so device pointers from the caller are valid here.  A caller whose thread has another
# device current is refused rather than switched: its pointers belong to that device.
function init()
    if !READY[]
        check(ccall(hip(:hipInit), Cint, (Cuint,), 0), :hipInit)
        READY[] = true
    end
    dev = Ref{Cint}(-1)
    check(ccall(hip(:hipGetDevice), Cint, (Ptr{Cint},), dev), :hipGetDevice)
    dev[] == 0 || error("MiniAOT: the library evaluates on HIP device 0, but device $(dev[]) is current")
    return nothing
end

function _alloc(nbytes::Integer)
    p = Ref{UInt64}(0)
    check(ccall(hip(:hipMalloc), Cint, (Ptr{UInt64}, Csize_t), p, nbytes), :hipMalloc)
    return p[]
end
_free(p::UInt64) = (ccall(hip(:hipFree), Cint, (UInt64,), p); nothing)
_htod(d::UInt64, s::Ptr, nbytes::Integer) =
    check(ccall(hip(:hipMemcpyHtoD), Cint, (UInt64, Ptr{Cvoid}, Csize_t), d, s, nbytes), :hipMemcpyHtoD)
_dtoh(d::Ptr, s::UInt64, nbytes::Integer) =
    check(ccall(hip(:hipMemcpyDtoH), Cint, (Ptr{Cvoid}, UInt64, Csize_t), d, s, nbytes), :hipMemcpyDtoH)
_dtod(d::UInt64, s::UInt64, nbytes::Integer) =
    check(ccall(hip(:hipMemcpyDtoD), Cint, (UInt64, UInt64, Csize_t), d, s, nbytes), :hipMemcpyDtoD)
_memset0(p::UInt64, nbytes::Integer) =
    check(ccall(hip(:hipMemsetD8), Cint, (UInt64, UInt8, Csize_t), p, 0x00, nbytes), :hipMemsetD8)

_launch(f::Ptr{Cvoid}, blocks::Int, threads::Int, params::Vector{Ptr{Cvoid}}, ::Vector{Csize_t}) = check(
    ccall(
        hip(:hipModuleLaunchKernel), Cint,
        (
            Ptr{Cvoid}, Cuint, Cuint, Cuint, Cuint, Cuint, Cuint, Cuint, Ptr{Cvoid},
            Ptr{Ptr{Cvoid}}, Ptr{Ptr{Cvoid}},
        ),
        f, Cuint(blocks), 1, 1, Cuint(threads), 1, 1, 0, C_NULL, params, C_NULL
    ), :hipModuleLaunchKernel
)

synchronize() = (init(); check(ccall(hip(:hipDeviceSynchronize), Cint, ()), :hipDeviceSynchronize))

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
        ccall(hip(:hipGetDevicePropertiesR0600), Cint, (Ptr{UInt8}, Cint), buf, 0),
        :hipGetDevicePropertiesR0600
    )
    n = findfirst(iszero, view(buf, 1161:1416))
    a = n === nothing ? "" : String(buf[1161:(1160 + n - 1)])
    startswith(a, "gfx") || error("MiniAOT: unexpected GPU architecture name \"$a\"")
    ARCH[] = a
    return a
end

# ── comgr: bitcode to a code object ─────────────────────────────────────────────

const AMD_COMGR_DATA_KIND_LOG = Cint(0x05)
const AMD_COMGR_DATA_KIND_BC = Cint(0x06)
const AMD_COMGR_DATA_KIND_EXECUTABLE = Cint(0x08)
const AMD_COMGR_ACTION_CODEGEN_BC_TO_RELOCATABLE = Cint(0x06)
const AMD_COMGR_ACTION_LINK_RELOCATABLE_TO_EXECUTABLE = Cint(0x09)

ccheck(r::Cint, call::Symbol) = (r == 0 || error("MiniAOT: comgr $call failed with status $r"); nothing)

function comgr_version()
    major, minor = Ref{Csize_t}(0), Ref{Csize_t}(0)
    ccall(comgr(:amd_comgr_get_version), Cvoid, (Ptr{Csize_t}, Ptr{Csize_t}), major, minor)
    return "$(major[]).$(minor[])"
end

# the first data object of `kind` in a data set, as bytes (empty when there is none)
function _comgr_bytes(set::UInt64, kind::Cint)
    n = Ref{Csize_t}(0)
    ccall(comgr(:amd_comgr_action_data_count), Cint, (UInt64, Cint, Ptr{Csize_t}), set, kind, n)
    n[] == 0 && return UInt8[]
    d = Ref{UInt64}(0)
    ccheck(
        ccall(comgr(:amd_comgr_action_data_get_data), Cint, (UInt64, Cint, Csize_t, Ptr{UInt64}), set, kind, 0, d),
        :action_data_get_data
    )
    sz = Ref{Csize_t}(0)
    ccheck(ccall(comgr(:amd_comgr_get_data), Cint, (UInt64, Ptr{Csize_t}, Ptr{UInt8}), d[], sz, C_NULL), :get_data)
    b = zeros(UInt8, sz[])
    ccheck(ccall(comgr(:amd_comgr_get_data), Cint, (UInt64, Ptr{Csize_t}, Ptr{UInt8}), d[], sz, b), :get_data)
    ccall(comgr(:amd_comgr_release_data), Cint, (UInt64,), d[])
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
    ccheck(ccall(comgr(:amd_comgr_create_data), Cint, (Cint, Ptr{UInt64}), AMD_COMGR_DATA_KIND_BC, data), :create_data)
    try
        GC.@preserve bc ccheck(
            ccall(comgr(:amd_comgr_set_data), Cint, (UInt64, Csize_t, Ptr{UInt8}), data[], length(bc), bc),
            :set_data
        )
        ccheck(ccall(comgr(:amd_comgr_set_data_name), Cint, (UInt64, Cstring), data[], "kernel.bc"), :set_data_name)
        for s in sets
            ccheck(ccall(comgr(:amd_comgr_create_data_set), Cint, (Ptr{UInt64},), s), :create_data_set)
        end
        ccheck(ccall(comgr(:amd_comgr_data_set_add), Cint, (UInt64, UInt64), sets[1][], data[]), :data_set_add)
        ccheck(ccall(comgr(:amd_comgr_create_action_info), Cint, (Ptr{UInt64},), info), :create_action_info)
        ccheck(
            ccall(comgr(:amd_comgr_action_info_set_isa_name), Cint, (UInt64, Cstring), info[], "amdgcn-amd-amdhsa--" * isa),
            :action_info_set_isa_name
        )
        ccheck(ccall(comgr(:amd_comgr_action_info_set_logging), Cint, (UInt64, Bool), info[], true), :set_logging)
        # comgr's codegen is unoptimized by default (849 instructions against 375 at -O3 for
        # an objective kernel on gfx906)
        opts = ["-O3"]
        optp = [pointer(o) for o in opts]
        GC.@preserve opts optp ccheck(
            ccall(
                comgr(:amd_comgr_action_info_set_option_list), Cint, (UInt64, Ptr{Ptr{UInt8}}, Csize_t),
                info[], optp, length(optp)
            ), :action_info_set_option_list
        )
        for (step, action) in (
                (1, AMD_COMGR_ACTION_CODEGEN_BC_TO_RELOCATABLE), (2, AMD_COMGR_ACTION_LINK_RELOCATABLE_TO_EXECUTABLE),
            )
            r = ccall(
                comgr(:amd_comgr_do_action), Cint, (Cint, UInt64, UInt64, UInt64),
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
        info[] == 0 || ccall(comgr(:amd_comgr_destroy_action_info), Cint, (UInt64,), info[])
        for s in sets
            s[] == 0 || ccall(comgr(:amd_comgr_destroy_data_set), Cint, (UInt64,), s[])
        end
        ccall(comgr(:amd_comgr_release_data), Cint, (UInt64,), data[])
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
    tmp = path * ".tmp" * string(getpid()) * "-" * string(rand(UInt64); base = 16)
    try
        mkpath(dir)
        write(tmp, obj)
        Base.Filesystem.rename(tmp, path)     # atomic: a concurrent reader sees all or nothing
    catch
        try
            rm(tmp; force = true)
        catch
        end
    end
    return obj
end

function _load(obj::Vector{UInt8}, entry::String)
    mod = Ref{Ptr{Cvoid}}(C_NULL)
    r = GC.@preserve obj ccall(hip(:hipModuleLoadData), Cint, (Ptr{Ptr{Cvoid}}, Ptr{UInt8}), mod, obj)
    r == 0 || return r, C_NULL
    fn = Ref{Ptr{Cvoid}}(C_NULL)
    check(
        ccall(hip(:hipModuleGetFunction), Cint, (Ptr{Ptr{Cvoid}}, Ptr{Cvoid}, Cstring), fn, mod[], entry),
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
