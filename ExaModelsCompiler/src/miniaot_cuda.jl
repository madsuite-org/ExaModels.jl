# MiniAOT's driver layer for `device = :cuda`: the CUDA driver API (libcuda) only.
# Included into `module MiniAOT` as `miniaot_driver.jl`.

const libcuda = "libcuda.so.1"

const CONTEXT = Ref{Ptr{Cvoid}}(C_NULL)

# The primary context of device 0: the same context CUDA.jl and the CUDA
# runtime use, so device pointers from the caller are valid here.
function init()
    if CONTEXT[] != C_NULL
        # a context is current per thread: a caller may come in on another thread
        cur = Ref{Ptr{Cvoid}}(C_NULL)
        check(ccall((:cuCtxGetCurrent, libcuda), Cint, (Ptr{Ptr{Cvoid}},), cur), :cuCtxGetCurrent)
        cur[] == C_NULL && check(ccall((:cuCtxSetCurrent, libcuda), Cint, (Ptr{Cvoid},), CONTEXT[]), :cuCtxSetCurrent)
        return nothing
    end
    check(ccall((:cuInit, libcuda), Cint, (Cuint,), 0), :cuInit)
    dev = Ref{Cint}(0)
    check(ccall((:cuDeviceGet, libcuda), Cint, (Ptr{Cint}, Cint), dev, 0), :cuDeviceGet)
    ctx = Ref{Ptr{Cvoid}}(C_NULL)
    check(
        ccall((:cuDevicePrimaryCtxRetain, libcuda), Cint, (Ptr{Ptr{Cvoid}}, Cint), ctx, dev[]),
        :cuDevicePrimaryCtxRetain
    )
    check(ccall((:cuCtxSetCurrent, libcuda), Cint, (Ptr{Cvoid},), ctx[]), :cuCtxSetCurrent)
    CONTEXT[] = ctx[]
    return nothing
end

function _alloc(nbytes::Integer)
    p = Ref{UInt64}(0)
    check(ccall((:cuMemAlloc_v2, libcuda), Cint, (Ptr{UInt64}, Csize_t), p, nbytes), :cuMemAlloc_v2)
    return p[]
end
_free(p::UInt64) = (ccall((:cuMemFree_v2, libcuda), Cint, (UInt64,), p); nothing)
_htod(d::UInt64, s::Ptr, nbytes::Integer) =
    check(ccall((:cuMemcpyHtoD_v2, libcuda), Cint, (UInt64, Ptr{Cvoid}, Csize_t), d, s, nbytes), :cuMemcpyHtoD_v2)
_dtoh(d::Ptr, s::UInt64, nbytes::Integer) =
    check(ccall((:cuMemcpyDtoH_v2, libcuda), Cint, (Ptr{Cvoid}, UInt64, Csize_t), d, s, nbytes), :cuMemcpyDtoH_v2)
_dtod(d::UInt64, s::UInt64, nbytes::Integer) =
    check(ccall((:cuMemcpyDtoD_v2, libcuda), Cint, (UInt64, UInt64, Csize_t), d, s, nbytes), :cuMemcpyDtoD_v2)
_memset0(p::UInt64, nbytes::Integer) =
    check(ccall((:cuMemsetD8_v2, libcuda), Cint, (UInt64, UInt8, Csize_t), p, 0x00, nbytes), :cuMemsetD8_v2)

function _function(image::Vector{UInt8}, entry::String)
    ptx = vcat(image, 0x00)      # PTX is read as a NUL-terminated string
    mod = Ref{Ptr{Cvoid}}(C_NULL)
    check(ccall((:cuModuleLoadData, libcuda), Cint, (Ptr{Ptr{Cvoid}}, Ptr{UInt8}), mod, ptx), :cuModuleLoadData)
    fn = Ref{Ptr{Cvoid}}(C_NULL)
    check(
        ccall((:cuModuleGetFunction, libcuda), Cint, (Ptr{Ptr{Cvoid}}, Ptr{Cvoid}, Cstring), fn, mod[], entry),
        :cuModuleGetFunction
    )
    return fn[]
end

_launch(f::Ptr{Cvoid}, blocks::Int, threads::Int, params::Vector{Ptr{Cvoid}}, ::Vector{Csize_t}) = check(
    ccall(
        (:cuLaunchKernel, libcuda), Cint,
        (
            Ptr{Cvoid}, Cuint, Cuint, Cuint, Cuint, Cuint, Cuint, Cuint, Ptr{Cvoid},
            Ptr{Ptr{Cvoid}}, Ptr{Ptr{Cvoid}},
        ),
        f, Cuint(blocks), 1, 1, Cuint(threads), 1, 1, 0, C_NULL, params, C_NULL
    ), :cuLaunchKernel
)

synchronize() = (init(); check(ccall((:cuCtxSynchronize, libcuda), Cint, ()), :cuCtxSynchronize))
