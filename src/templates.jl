# Convert array to the appropriate device using Adapt.jl.
convert_array(v, ::Nothing) = v
convert_array(v, backend) = adapt(backend, v)
# The same, for data of a core whose number type is `T`. A backend without
# Float64 (Metal) rewrites Float64 data to `T`; every other backend ignores `T`.
convert_array(v, backend, ::Type) = convert_array(v, backend)
convert_array(v, ::Nothing, ::Type) = v

# The number type a core requested in `T` stores on `backend`. A backend without
# Float64 maps Float64 to a type it has (Metal: see `float64_emulation`).
target_type(backend, ::Type{T}) where {T} = T

# The type that stands in for Float64 where only `T` is available: `T` itself,
# or MultiFloats' Float32x2 for Float32 when MultiFloats is loaded (its
# extension adds the method).
float64_emulation(::Type{T}) where {T} = T

# Walks a function through Adapt and hands every array it holds to the backend's
# `convert_array`, which a backend may specialize (Metal rewrites Float64). A
# backend's `convert_array` is not itself safe on a function: Metal's broadcasts
# over its argument.
struct _BackendAdaptor{B, T}
    backend::B
end
_BackendAdaptor(backend::B, ::Type{T}) where {B, T} = _BackendAdaptor{B, T}(backend)
Adapt.adapt_storage(to::_BackendAdaptor{B, T}, x::AbstractArray) where {B, T} = convert_array(x, to.backend, T)

# The function of a generator that runs on `backend`, with the arrays it captures
# moved there.
convert_function(f, ::Nothing, ::Type) = f
convert_function(f, backend, ::Type{T}) where {T} = adapt(_BackendAdaptor(backend, T), f)

# Recursively replace Float64 with another floating-point type `S` in scalars,
# containers, and the fields of arbitrary structs. Used by backend extensions
# (Metal, oneAPI) that either reject Float64 outright or perform poorly on it:
# `S` is the core's number type there (Float32, or MultiFloats' Float32x2).
# Type-stable via multiple dispatch on leaf types and Val(fieldcount(T)) on the
# generic struct path.
replace_float64(x::Float64, ::Type{S}) where {S} = S(x)
replace_float64(x::Tuple, ::Type{S}) where {S} = map(y -> replace_float64(y, S), x)
replace_float64(x::NamedTuple, ::Type{S}) where {S} = map(y -> replace_float64(y, S), x)
replace_float64(x::AbstractArray{Float64}, ::Type{S}) where {S} = S.(x)
replace_float64(x::AbstractArray{T}, ::Type{S}) where {T, S} =
    _contains_float64(T) ? (y -> replace_float64(y, S)).(x) : x
@inline replace_float64(x::T, ::Type{S}) where {T, S} =
    _contains_float64(T) ? _rebuild_float(x, S, Val(fieldcount(T))) : x

replace_float_64_by_32(x) = replace_float64(x, Float32)

# Whether a Float64 can occur anywhere inside a value of type `T`. Values of
# Float64-free types are returned as they are: there is nothing to rewrite, and
# the rebuild is not a safe no-op for them. On Julia 1.13.2 the broadcast of
# the struct rebuild over an array of nested isbits structs returns corrupt
# elements (the scalar call is right, the broadcast is not; 1.12 is right on
# both), measured 2026-10-19 on an M1 Air with the test suite's I1/I2 index
# structs: it was the augmentation iterators of luksan_struct arriving on the
# device as garbage that took the metal CI leg red on 1.13.
_contains_float64(::Type{Float64}) = true
_contains_float64(::Type{<:AbstractArray{T}}) where {T} = _contains_float64(T)
_contains_float64(::Type{T}) where {T <: Tuple} = any(_contains_float64, fieldtypes(T))
_contains_float64(::Type{<:NamedTuple{names, T}}) where {names, T} = _contains_float64(T)
function _contains_float64(::Type{T}) where {T}
    isconcretetype(T) || return true      # abstract or unknown: rewrite to be safe
    isprimitivetype(T) && return false
    return any(_contains_float64, fieldtypes(T))
end
@inline _rebuild_float(x, ::Type, ::Val{0}) = x
@inline function _rebuild_float(x::T, ::Type{S}, ::Val{N}) where {T, S, N}
    # Rebuild via the type's unparameterized constructor (T.name.wrapper), so a
    # parametric struct with Float64 fields reconstructs with fields of type S.
    # Try the explicit S parameterization first, then constructor inference;
    # structs whose constructors accept neither (e.g. concretely Float64-typed
    # fields) are returned unchanged.
    W = T.name.wrapper
    vals = ntuple(i -> replace_float64(getfield(x, i), S), Val(N))
    try
        return W{S}(vals...)
    catch
        try
            return W(vals...)
        catch
            return x
        end
    end
end

# to avoid type privacy
sort!(array; kwargs...) = Base.sort!(array; kwargs...)

# Placeholder for ExaModels.Optimizer
global Optimizer
