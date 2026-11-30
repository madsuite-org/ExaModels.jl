# MiniAOT: run PTX kernels from a trimmed library, through the CUDA driver only.
#
# Vendored into every library compiled with `device = :cuda`; it has no
# dependencies, so nothing here moves when CUDA.jl does.  The contract with the
# build step (ext/ExaModelsCompilerCUDAExt.jl) is:
#   - a kernel's first PTX parameter is CUDA.jl's kernel state, passed as zeros;
#   - every other argument is an isbits value passed by value, in Julia layout;
#   - zero-size arguments have no PTX parameter and are skipped.
# A kernel that throws therefore faults instead of reporting where; the
# callbacks it serves are written not to throw.
module MiniAOT

const libcuda = "libcuda.so.1"

struct CUDAError <: Exception
    call::Symbol
    code::Cint
end
@inline check(r::Cint, call::Symbol) = (r == 0 || throw(CUDAError(call, r)); nothing)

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

mutable struct Buffer{T}
    ptr::UInt64
    len::Int
    function Buffer{T}(len::Integer) where {T}
        init()
        p = Ref{UInt64}(0)
        len > 0 && check(
            ccall(
                (:cuMemAlloc_v2, libcuda), Cint, (Ptr{UInt64}, Csize_t), p,
                len * sizeof(T)
            ), :cuMemAlloc_v2
        )
        b = new{T}(p[], Int(len))
        finalizer(free!, b)
        return b
    end
end
Buffer(a::Vector{T}) where {T} = upload!(Buffer{T}(length(a)), a)
Base.length(b::Buffer) = b.len
free!(b::Buffer) = (b.ptr == 0 || ccall((:cuMemFree_v2, libcuda), Cint, (UInt64,), b.ptr); b.ptr = 0; nothing)
devptr(b::Buffer{T}) where {T} = reinterpret(Core.LLVMPtr{T, 1}, b.ptr)

function upload!(d::Buffer{T}, s::Vector{T}) where {T}
    isempty(s) && return d
    GC.@preserve s check(
        ccall(
            (:cuMemcpyHtoD_v2, libcuda), Cint, (UInt64, Ptr{T}, Csize_t),
            d.ptr, s, sizeof(T) * length(s)
        ), :cuMemcpyHtoD_v2
    )
    return d
end
function download(s::Buffer{T}) where {T}
    d = Vector{T}(undef, s.len)
    isempty(d) && return d
    GC.@preserve d check(
        ccall(
            (:cuMemcpyDtoH_v2, libcuda), Cint, (Ptr{T}, UInt64, Csize_t),
            d, s.ptr, sizeof(T) * s.len
        ), :cuMemcpyDtoH_v2
    )
    return d
end
# Copies between a raw device pointer (as a cnlp device callback receives it) and host memory.
function dtoh(p::Ptr{T}, n::Int) where {T}
    d = Vector{T}(undef, n)
    n == 0 && return d
    GC.@preserve d check(
        ccall(
            (:cuMemcpyDtoH_v2, libcuda), Cint, (Ptr{T}, UInt64, Csize_t),
            d, reinterpret(UInt64, p), sizeof(T) * n
        ), :cuMemcpyDtoH_v2
    )
    return d
end
function htod!(p::Ptr{T}, s::Vector{T}) where {T}
    isempty(s) && return nothing
    GC.@preserve s check(
        ccall(
            (:cuMemcpyHtoD_v2, libcuda), Cint, (UInt64, Ptr{T}, Csize_t),
            reinterpret(UInt64, p), s, sizeof(T) * length(s)
        ), :cuMemcpyHtoD_v2
    )
    return nothing
end
function zero!(p::Core.LLVMPtr{T, 1}, n::Int) where {T}
    n > 0 && check(
        ccall(
            (:cuMemsetD8_v2, libcuda), Cint, (UInt64, UInt8, Csize_t),
            reinterpret(UInt64, p), 0x00, sizeof(T) * n
        ), :cuMemsetD8_v2
    )
    return nothing
end

mutable struct Kernel
    entry::String
    state_bytes::Int
    ptx::Vector{UInt8}           # NUL-terminated
    func::Ptr{Cvoid}
end
Kernel(entry::String, state_bytes::Int, ptx::String) =
    Kernel(entry, state_bytes, Vector{UInt8}(ptx * "\0"), C_NULL)

function getfunction(k::Kernel)
    k.func == C_NULL || return k.func
    init()
    mod = Ref{Ptr{Cvoid}}(C_NULL)
    GC.@preserve k check(
        ccall(
            (:cuModuleLoadData, libcuda), Cint, (Ptr{Ptr{Cvoid}}, Ptr{UInt8}),
            mod, k.ptx
        ), :cuModuleLoadData
    )
    fn = Ref{Ptr{Cvoid}}(C_NULL)
    check(
        ccall(
            (:cuModuleGetFunction, libcuda), Cint, (Ptr{Ptr{Cvoid}}, Ptr{Cvoid}, Cstring),
            fn, mod[], k.entry
        ), :cuModuleGetFunction
    )
    k.func = fn[]
    return k.func
end

# zero-size arguments have no PTX parameter
_nonghost(::Tuple{}) = ()
_nonghost(a::Tuple) = sizeof(typeof(first(a))) == 0 ? _nonghost(Base.tail(a)) :
    (first(a), _nonghost(Base.tail(a))...)

"""
    launch(k, n, args...)

Launch `k` over `n` threads, 256 per block, on the default stream.
"""
function launch(k::Kernel, n::Int, args::Vararg{Any, N}) where {N}
    n <= 0 && return nothing
    f = getfunction(k)
    refs = map(Ref, _nonghost(args))
    state = zeros(UInt8, max(k.state_bytes, 1))
    GC.@preserve refs state begin
        params = Ptr{Cvoid}[pointer(state), map(r -> Base.unsafe_convert(Ptr{Cvoid}, r), refs)...]
        GC.@preserve params check(
            ccall(
                (:cuLaunchKernel, libcuda), Cint,
                (
                    Ptr{Cvoid}, Cuint, Cuint, Cuint, Cuint, Cuint, Cuint, Cuint, Ptr{Cvoid},
                    Ptr{Ptr{Cvoid}}, Ptr{Ptr{Cvoid}},
                ),
                f, Cuint(cld(n, 256)), 1, 1, Cuint(256), 1, 1, 0, C_NULL,
                params, C_NULL
            ), :cuLaunchKernel
        )
    end
    return nothing
end

synchronize() = (init(); check(ccall((:cuCtxSynchronize, libcuda), Cint, ()), :cuCtxSynchronize))

"""
    copy!(dst, src, n)

Copy `n` elements between device pointers.
"""
function copy!(dst::Core.LLVMPtr{T, 1}, src::Core.LLVMPtr{T, 1}, n::Int) where {T}
    n > 0 && check(
        ccall(
            (:cuMemcpyDtoD_v2, libcuda), Cint, (UInt64, UInt64, Csize_t),
            reinterpret(UInt64, dst), reinterpret(UInt64, src), sizeof(T) * n
        ), :cuMemcpyDtoD_v2
    )
    return nothing
end

"""
    offset(p, k)

The device pointer `k` elements past `p`.
"""
offset(p::Core.LLVMPtr{T, 1}, k::Int) where {T} = reinterpret(Core.LLVMPtr{T, 1}, reinterpret(UInt64, p) + UInt64(sizeof(T) * k))

"""
    Seg(dst, a, b = Int[], c = Float64[])

An index program `y[dst[k]] += term(k)` on the device, its entries grouped by
destination: segment `s` adds the entries `ptr[s]:(ptr[s + 1] - 1)` into `y[dstu[s]]`,
so one thread per destination needs no atomics.
"""
struct Seg
    dstu::Buffer{Int}
    ptr::Buffer{Int}
    a::Buffer{Int}
    b::Buffer{Int}
    c::Buffer{Float64}
    ns::Int
    ne::Int
end
function Seg(dst::Vector{Int}, a::Vector{Int}, b::Vector{Int} = Int[], c::Vector{Float64} = Float64[])
    p = sortperm(dst)
    dstu = Int[]
    ptr = Int[1]
    for k in eachindex(p)
        d = dst[p[k]]
        if k == 1 || d != dst[p[k - 1]]
            push!(dstu, d)
            push!(ptr, ptr[end])
        end
        ptr[end] += 1
    end
    return Seg(
        Buffer(dstu), Buffer(ptr), Buffer(a[p]), Buffer(isempty(b) ? b : b[p]),
        Buffer(isempty(c) ? c : c[p]), length(dstu), length(dst),
    )
end

end # module MiniAOT
