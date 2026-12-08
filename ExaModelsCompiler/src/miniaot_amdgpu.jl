# MiniAOT's driver layer for `device = :amdgpu`: the HIP runtime (libamdhip64) only.
# Included into `module MiniAOT` as `miniaot_driver.jl`.
#
# ROCm registers its library directory with the dynamic loader, so the unversioned
# name resolves to the installed ROCm.  The kernels are HSA code objects, native
# to the GPU architectures they were built for.

const libhip = "libamdhip64.so"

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

function _function(image::Vector{UInt8}, entry::String)
    mod = Ref{Ptr{Cvoid}}(C_NULL)
    check(ccall((:hipModuleLoadData, libhip), Cint, (Ptr{Ptr{Cvoid}}, Ptr{UInt8}), mod, image), :hipModuleLoadData)
    fn = Ref{Ptr{Cvoid}}(C_NULL)
    check(
        ccall((:hipModuleGetFunction, libhip), Cint, (Ptr{Ptr{Cvoid}}, Ptr{Cvoid}, Cstring), fn, mod[], entry),
        :hipModuleGetFunction
    )
    return fn[]
end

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
