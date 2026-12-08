# MiniAOT: run GPU kernels compiled ahead of time from a trimmed library, through
# the vendor driver only.
#
# Vendored into every library compiled with a `device`; it has no dependencies, so
# nothing here moves when CUDA.jl or AMDGPU.jl does.  The driver calls live in
# `miniaot_driver.jl`, which the build copies from `miniaot_<device>.jl`.  The
# contract with the build step (the device extension in ext/) is:
#   - a kernel's first parameter is the GPU package's kernel state, passed as zeros;
#   - every other argument is an isbits value, in Julia layout;
#   - zero-size arguments have no kernel parameter and are skipped.
# A kernel that throws therefore faults instead of reporting where; the
# callbacks it serves are written not to throw.
module MiniAOT

struct DriverError <: Exception
    call::Symbol
    code::Cint
end
@inline check(r::Cint, call::Symbol) = (r == 0 || throw(DriverError(call, r)); nothing)

# init(), synchronize(), _alloc, _free, _htod, _dtoh, _dtod, _memset0, _function, _launch
include("miniaot_driver.jl")

mutable struct Buffer{T}
    ptr::UInt64
    len::Int
    function Buffer{T}(len::Integer) where {T}
        init()
        b = new{T}(len > 0 ? _alloc(len * sizeof(T)) : UInt64(0), Int(len))
        finalizer(free!, b)
        return b
    end
end
Buffer(a::Vector{T}) where {T} = upload!(Buffer{T}(length(a)), a)
Base.length(b::Buffer) = b.len
free!(b::Buffer) = (b.ptr == 0 || _free(b.ptr); b.ptr = 0; nothing)
devptr(b::Buffer{T}) where {T} = reinterpret(Core.LLVMPtr{T, 1}, b.ptr)

function upload!(d::Buffer{T}, s::Vector{T}) where {T}
    isempty(s) && return d
    GC.@preserve s _htod(d.ptr, pointer(s), sizeof(T) * length(s))
    return d
end
function download(s::Buffer{T}) where {T}
    d = Vector{T}(undef, s.len)
    isempty(d) && return d
    GC.@preserve d _dtoh(pointer(d), s.ptr, sizeof(T) * s.len)
    return d
end
# Copies between a raw device pointer (as a cnlp device callback receives it) and host memory.
function dtoh(p::Ptr{T}, n::Int) where {T}
    d = Vector{T}(undef, n)
    n == 0 && return d
    init()
    GC.@preserve d _dtoh(pointer(d), reinterpret(UInt64, p), sizeof(T) * n)
    return d
end
function htod!(p::Ptr{T}, s::Vector{T}) where {T}
    isempty(s) && return nothing
    init()
    GC.@preserve s _htod(reinterpret(UInt64, p), pointer(s), sizeof(T) * length(s))
    return nothing
end
function zero!(p::Core.LLVMPtr{T, 1}, n::Int) where {T}
    n > 0 && _memset0(reinterpret(UInt64, p), sizeof(T) * n)
    return nothing
end

mutable struct Kernel
    entry::String
    state_bytes::Int
    images::Vector{Vector{UInt8}}   # PTX (NUL-terminated), or one code object per GPU architecture
    func::Ptr{Cvoid}
end
Kernel(entry::String, state_bytes::Int, image::String) = Kernel(entry, state_bytes, [image])
Kernel(entry::String, state_bytes::Int, images::Vector{String}) =
    Kernel(entry, state_bytes, [Vector{UInt8}(i * "\0") for i in images], C_NULL)

# The first image the driver accepts: a code object built for another architecture
# fails to load, and the next one is tried.
function getfunction(k::Kernel)
    k.func == C_NULL || return k.func
    init()
    err = nothing
    for image in k.images
        try
            k.func = GC.@preserve image _function(image, k.entry)
            return k.func
        catch e
            e isa DriverError || rethrow()
            err = e
        end
    end
    throw(err::DriverError)
end

# zero-size arguments have no kernel parameter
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
        GC.@preserve params _launch(f, cld(n, 256), 256, params)
    end
    return nothing
end

"""
    copy!(dst, src, n)

Copy `n` elements between device pointers.
"""
function copy!(dst::Core.LLVMPtr{T, 1}, src::Core.LLVMPtr{T, 1}, n::Int) where {T}
    n > 0 && _dtod(reinterpret(UInt64, dst), reinterpret(UInt64, src), sizeof(T) * n)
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
