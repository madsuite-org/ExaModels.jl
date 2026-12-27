# local.jl: derivatives of a term over its distinct variables
#
# The adjoint tree of a term is large (kilobytes for an AC power flow term), so on a
# device it is staged into per-thread local memory, and walking it writes to the
# output once per leaf pair. Here every operation returns its value, its gradient and
# its packed Hessian over the term's distinct variables instead of a tree node, and
# each derivative entry is written once, at the end. The results are a few numbers,
# which the compiler keeps in registers.
#
# Which leaves are the same variable is found by the host probe and kept in a type
# (`LocalMap`), stored where a `Compressor` would be. Structural zeros and ones are
# types as well (`_Z`, `_U`), so that arithmetic with them is compiled away and the
# Hessian entries that are always zero are not part of the sparsity pattern.
#
# The operations themselves are the registered ones: they build their result with
# `AdjointNode1`, `AdjointNode2`, `SecondAdjointNode1` and `SecondAdjointNode2`, whose
# methods for local operands combine the derivatives. A term this file does not cover
# (too many variables, a buffered subexpression) keeps its `Compressor`.

struct _Z end   # structural zero
struct _U end   # structural one

@inline _ladd(::_Z, ::_Z) = _Z()
@inline _ladd(::_Z, b) = b
@inline _ladd(a, ::_Z) = a
@inline _ladd(a, b) = a + b
@inline _ladd(::_U, b) = one(b) + b
@inline _ladd(a, ::_U) = a + one(a)
@inline _ladd(::_U, ::_Z) = _U()
@inline _ladd(::_Z, ::_U) = _U()
@inline _ladd(::_U, ::_U) = 2
@inline _lneg(::_Z) = _Z()
@inline _lneg(::_U) = -1
@inline _lneg(a) = -a
# the first factor is the adjoint: when it is zero the product is zero (see `_amul`)
@inline _lmul(::_Z, ::_Z) = _Z()
@inline _lmul(::_Z, b) = _Z()
@inline _lmul(a, ::_Z) = _Z()
@inline _lmul(::_Z, ::_U) = _Z()
@inline _lmul(::_U, ::_Z) = _Z()
@inline _lmul(::_U, ::_U) = _U()
@inline _lmul(::_U, b) = b
@inline _lmul(a, ::_U) = a
@inline _lmul(a, b) = _amul(a, b)

# value and gradient; value, gradient and Hessian (upper triangle, row by row)
struct LocalNode1{T, G} <: AbstractAdjointNode
    x::T
    g::G
end
struct LocalNode2{T, G, H} <: AbstractSecondAdjointNode
    x::T
    g::G
    h::H
end

# ── combining ────────────────────────────────────────────────────────────────
@inline _lscale(a, g::Tuple) = map(v -> _lmul(a, v), g)
@inline _lsum(a::Tuple, b::Tuple) = map(_ladd, a, b)
# h * g * g'
@inline _lquad(h, ::Tuple{}) = ()
@inline function _lquad(h, g::Tuple)
    w = _lmul(h, g[1])
    return (map(v -> _lmul(w, v), g)..., _lquad(h, Base.tail(g))...)
end
# h * (a * b' + b * a')
@inline _lcross(h, ::Tuple{}, ::Tuple{}) = ()
@inline function _lcross(h, a::Tuple, b::Tuple)
    wa = _lmul(h, a[1])
    wb = _lmul(h, b[1])
    return (map((u, v) -> _ladd(_lmul(wa, v), _lmul(wb, u)), a, b)..., _lcross(h, Base.tail(a), Base.tail(b))...)
end

@inline AdjointNode1(f, x, y, a::LocalNode1) = LocalNode1(x, _lscale(y, a.g))
@inline AdjointNode2(f, x, y1, y2, a::LocalNode1, b::LocalNode1) =
    LocalNode1(x, _lsum(_lscale(y1, a.g), _lscale(y2, b.g)))
@inline AdjointNode2(f, x, y1, y2, a::LocalNode1, b::AdjointNull) = LocalNode1(x, _lscale(y1, a.g))
@inline AdjointNode2(f, x, y1, y2, a::AdjointNull, b::LocalNode1) = LocalNode1(x, _lscale(y2, b.g))

const _Fixed{F} = Union{FirstFixed{F}, SecondFixed{F}}
@inline SecondAdjointNode1(f, x, y, h, a::LocalNode2) =
    LocalNode2(x, _lscale(y, a.g), _lsum(_lscale(y, a.h), _lquad(h, a.g)))
@inline SecondAdjointNode1(f::Union{typeof(+), _Fixed{typeof(+)}, SecondFixed{typeof(-)}}, x, y, h, a::LocalNode2) =
    LocalNode2(x, a.g, a.h)
@inline SecondAdjointNode1(f::Union{typeof(-), FirstFixed{typeof(-)}}, x, y, h, a::LocalNode2) =
    LocalNode2(x, map(_lneg, a.g), map(_lneg, a.h))
@inline SecondAdjointNode1(f::Union{_Fixed{typeof(*)}, SecondFixed{typeof(/)}}, x, y, h, a::LocalNode2) =
    LocalNode2(x, _lscale(y, a.g), _lscale(y, a.h))

@inline function SecondAdjointNode2(f, x, y1, y2, h11, h12, h22, a::LocalNode2, b::LocalNode2)
    g = _lsum(_lscale(y1, a.g), _lscale(y2, b.g))
    h = _lsum(_lsum(_lscale(y1, a.h), _lscale(y2, b.h)), _lcross(h12, a.g, b.g))
    return LocalNode2(x, g, _lsum(h, _lsum(_lquad(h11, a.g), _lquad(h22, b.g))))
end
@inline SecondAdjointNode2(f::typeof(+), x, y1, y2, h11, h12, h22, a::LocalNode2, b::LocalNode2) =
    LocalNode2(x, _lsum(a.g, b.g), _lsum(a.h, b.h))
@inline SecondAdjointNode2(f::typeof(-), x, y1, y2, h11, h12, h22, a::LocalNode2, b::LocalNode2) =
    LocalNode2(x, _lsum(a.g, map(_lneg, b.g)), _lsum(a.h, map(_lneg, b.h)))
@inline SecondAdjointNode2(f::typeof(*), x, y1, y2, h11, h12, h22, a::LocalNode2, b::LocalNode2) = LocalNode2(
    x, _lsum(_lscale(y1, a.g), _lscale(y2, b.g)),
    _lsum(_lsum(_lscale(y1, a.h), _lscale(y2, b.h)), _lcross(_U(), a.g, b.g)),
)
# a constant operand
@inline SecondAdjointNode2(f, x, y1, y2, h11, h12, h22, a::LocalNode2, b::SecondAdjointNull) =
    SecondAdjointNode1(SecondFixed(f), x, y1, h11, a)
@inline SecondAdjointNode2(f, x, y1, y2, h11, h12, h22, a::SecondAdjointNull, b::LocalNode2) =
    SecondAdjointNode1(FirstFixed(f), x, y2, h22, b)
for F in (:+, :-, :*)   # resolve the ambiguity with the methods above
    @eval @inline SecondAdjointNode2(f::typeof($F), x, y1, y2, h11, h12, h22, a::LocalNode2, b::SecondAdjointNull) =
        SecondAdjointNode1(SecondFixed(f), x, y1, h11, a)
    @eval @inline SecondAdjointNode2(f::typeof($F), x, y1, y2, h11, h12, h22, a::SecondAdjointNull, b::LocalNode2) =
        SecondAdjointNode1(FirstFixed(f), x, y2, h22, b)
end

# ── numbering ────────────────────────────────────────────────────────────────
abstract type AbstractLocalMap{N, S} end

"""
    LocalMap{N, S}

Stored in a [`SIMDFunction`](@ref) in place of a `Compressor` when the derivatives of
the term are evaluated over its `N` distinct variables. `S` mirrors the expression
tree: `Val{K}` at a variable, a tuple of the children's maps at an operation, and
`Nothing` where there is no variable.
"""
struct LocalMap{N, S} <: AbstractLocalMap{N, S} end

"""
    SpreadMap{N, S}

The [`LocalMap`](@ref) of a block on a device. The entries of a block of `n` rows are
stored entry by entry (all rows' first entry, then all rows' second one), so that
neighboring threads write to neighboring addresses.
"""
struct SpreadMap{N, S} <: AbstractLocalMap{N, S}
    n::Int
end
# the slot of entry `e` of a row whose offset is `o`
@inline _slot(::LocalMap, o, e) = o + e
@inline _slot(m::SpreadMap, o, e) = o + (e - 1) * m.n + 1
@inline _spread(::LocalMap{N, S}, n) where {N, S} = SpreadMap{N, S}(n)
@inline _spread(c, n) = c
_spread_step(::LocalMap, step) = 1
_spread_step(c, step) = step
function _spread(f::SIMDFunction, n::Int)
    return SIMDFunction(
        f.f, _spread(f.comp1, n), _spread(f.comp2, n), f.o0, f.o1, f.o2,
        _spread_step(f.comp1, f.o1step), _spread_step(f.comp2, f.o2step),
    )
end

# a variable index carrying its number, and its value at a row
struct LocalIndex{K, I} <: AbstractNode
    i::I
end
struct LocalSlot{K}
    i::Int
end
@inline (n::LocalIndex{K, I})(i, x, θ) where {K, I <: AbstractNode} = LocalSlot{K}(n.i(i, x, θ))
@inline (n::LocalIndex{K, I})(i, x, θ) where {K, I} = LocalSlot{K}(n.i)

@inline _number(n, ::Type{Nothing}) = n
@inline function _number(n::Var{I}, ::Type{Val{K}}) where {I, K}
    i = LocalIndex{K, I}(n.i)
    return Var{typeof(i)}(i)
end
@inline function _number(n::Node1{F}, ::Type{Tuple{A}}) where {F, A}
    a = _number(n.inner, A)
    return Node1{F, typeof(a)}(a)
end
@inline function _number(n::Node2{F}, ::Type{Tuple{A, B}}) where {F, A, B}
    a = _number(n.inner1, A)
    b = _number(n.inner2, B)
    return Node2{F, typeof(a), typeof(b)}(a, b)
end

# the index of each variable at row `p`, by number
@inline _indices(n, ::Type{Nothing}, p, c) = c
@inline function _indices(n::Var, ::Type{Val{K}}, p, c::NTuple{N, Int}) where {K, N}
    i = _index(n.i, p)
    return ntuple(k -> k == K ? i : c[k], Val(N))
end
@inline _indices(n::Node1, ::Type{Tuple{A}}, p, c) where {A} = _indices(n.inner, A, p, c)
@inline _indices(n::Node2, ::Type{Tuple{A, B}}, p, c) where {A, B} =
    _indices(n.inner2, B, p, _indices(n.inner1, A, p, c))
@inline _index(i::AbstractNode, p) = Int(i(p, nothing, nothing))
@inline _index(i, p) = Int(i)

# the source of the variables: `AdjointNodeSource(LocalVector{N}(x))`
struct LocalVector{N, T, V}
    x::V
end
@inline LocalVector{N}(x::V) where {N, V} = LocalVector{N, eltype(V), V}(x)
Base.eltype(::Type{LocalVector{N, T, V}}) where {N, T, V} = T
@inline _unit(::Val{K}, ::Val{N}) where {K, N} = ntuple(k -> k == K ? _U() : _Z(), Val(N))
@inline Base.getindex(s::AdjointNodeSource{<:LocalVector{N}}, i::LocalSlot{K}) where {N, K} =
    LocalNode1((@inbounds s.inner.x[i.i]), _unit(Val(K), Val(N)))
@inline Base.getindex(s::SecondAdjointNodeSource{<:LocalVector{N}}, i::LocalSlot{K}) where {N, K} =
    LocalNode2((@inbounds s.inner.x[i.i]), _unit(Val(K), Val(N)), ntuple(k -> _Z(), Val((N * (N + 1)) ÷ 2)))
# the probe evaluates at `Identity`, where a variable passes itself
@inline Base.getindex(s::AdjointNodeSource{<:LocalVector}, v::Var{<:LocalIndex{K}}) where {K} = s[LocalSlot{K}(1)]
@inline Base.getindex(s::SecondAdjointNodeSource{<:LocalVector}, v::Var{<:LocalIndex{K}}) where {K} = s[LocalSlot{K}(1)]

# ── evaluation of one row ────────────────────────────────────────────────────
@inline _lgradient(f, ::AbstractLocalMap{N, S}, p, x, θ) where {N, S} =
    _number(_ltree(f), S)(p, AdjointNodeSource(LocalVector{N}(x)), θ).g
@inline _lhessian(f, ::AbstractLocalMap{N, S}, p, x, θ) where {N, S} =
    _number(_ltree(f), S)(p, SecondAdjointNodeSource(LocalVector{N}(x)), θ).h
@inline _lindices(f, ::AbstractLocalMap{N, S}, p) where {N, S} =
    _indices(_ltree(f), S, p, ntuple(k -> 0, Val(N)))
@inline _family_tree(f::SIMDFunction) = _pair_second(f.f)
@inline _pair_second(p::Pair) = p.second
@inline _pair_second(t) = t
# the merged host loops pass the tree itself
@inline _ltree(f::SIMDFunction) = _family_tree(f)
@inline _ltree(t) = _pair_second(t)

@inline function sjacobian!(y1, y2, f, p, x, θ, comp::AbstractLocalMap, o0, o1, adj)
    return _lput1!(y1, y2, _lgradient(f, comp, p, x, θ), _lindices(f, comp, p), comp, o0, o1, adj)
end
@inline function sgradient!(y, f, p, x, θ, comp::AbstractLocalMap, o1, adj)
    _lput1!(y, _lgradient(f, comp, p, x, θ), _lindices(f, comp, p), comp, o1, adj)
    return y
end
# `adj2` is zero for every block except the stages of a buffered expression, which
# do not use a `LocalMap`
@inline function shessian!(y1, y2, f, p, x, θ, comp::AbstractLocalMap, o2, adj1, adj2)
    return _lput2!(y1, y2, _lhessian(f, comp, p, x, θ), _lindices(f, comp, p), comp, o2, adj1)
end

# Every entry has its own slot, so it is assigned, not added.
const _ProdArg = Tuple{V1, V2} where {V1 <: AbstractVector, V2 <: AbstractVector}
@inline function _lput1!(y1, y2, g::NTuple{N, Any}, c, m, o0, o1, adj) where {N}
    return ntuple(k -> (_lset1!(y1, y2, g[k], c[k], o0, _slot(m, o1, k), adj); nothing), Val(N))
end
@inline _lset1!(y1, y2, g, i, o0, e, adj) = @inbounds y1[e] = _lmul(adj, g)
@inline _lset1!((y, v)::_ProdArg, y2, g, i, o0, e, adj) = @inbounds y[o0] += _lmul(adj, g) * v[i]
@inline _lset1!(y1, (y, v)::_ProdArg, g, i, o0, e, adj) = @inbounds y[i] += _lmul(adj, g) * v[o0]
@inline function _lset1!(y1::V, y2::V, g, i, o0, e, adj) where {I <: Integer, V <: AbstractVector{I}}
    @inbounds y1[e] = o0
    return @inbounds y2[e] = i
end
@inline _lset1!(y1::V, y2, g, i, o0, e, adj) where {V <: AbstractVector{Tuple{Tuple{Int, Int}, Int}}} =
    @inbounds y1[e] = ((o0, i), e)
@inline function _lput1!(y, g::NTuple{N, Any}, c, m, o1, adj) where {N}
    return ntuple(k -> (_lset1!(y, g[k], c[k], _slot(m, o1, k), adj); nothing), Val(N))
end
@inline _lset1!(y, g, i, e, adj) = @inbounds y[e] = _lmul(adj, g)
@inline _lset1!(y::V, g, i, e, adj) where {V <: AbstractVector{Tuple{Int, Int}}} = @inbounds y[e] = (i, e)

# the packed upper triangle, row by row, without the structural zeros
@inline _lput2!(y1, y2, h, c, m, o2, adj) = _lput2!(y1, y2, h, _lpairs(c), m, o2, adj, 1)
@inline _lput2!(y1, y2, ::Tuple{}, ::Tuple{}, m, o2, adj, e) = nothing
@inline _lput2!(y1, y2, h::Tuple{_Z, Vararg}, ij, m, o2, adj, e) = _lput2!(y1, y2, Base.tail(h), Base.tail(ij), m, o2, adj, e)
@inline function _lput2!(y1, y2, h::Tuple, ij, m, o2, adj, e)
    i, j, diagonal = ij[1]
    _lset2!(y1, y2, h[1], i, j, diagonal, _slot(m, o2, e), adj)
    return _lput2!(y1, y2, Base.tail(h), Base.tail(ij), m, o2, adj, e + 1)
end
@inline _lpairs(::Tuple{}) = ()
@inline _lpairs(c::Tuple) =
    ((c[1], c[1], Val(true)), map(j -> (c[1], j, Val(false)), Base.tail(c))..., _lpairs(Base.tail(c))...)

# two different variables of the pattern can be the same variable at a row
@inline _lset2!(y1, y2, h, i, j, ::Val{true}, e, adj) = @inbounds y1[e] = _lmul(adj, h)
@inline function _lset2!(y1, y2, h, i, j, ::Val{false}, e, adj)
    v = _lmul(adj, h)
    return @inbounds y1[e] = ifelse(i == j, 2 * v, v)
end
@inline _lset2!((y, v)::_ProdArg, y2, h, i, j, ::Val{true}, e, adj) = @inbounds y[i] += _lmul(adj, h) * v[i]
@inline function _lset2!((y, v)::_ProdArg, y2, h, i, j, ::Val{false}, e, adj)
    a = _lmul(adj, h)
    @inbounds y[i] += a * v[j]
    return @inbounds y[j] += a * v[i]
end
for D in (true, false)
    @eval @inline function _lset2!(y1::V, y2::V, h, i, j, ::Val{$D}, e, adj) where {I <: Integer, V <: AbstractVector{I}}
        @inbounds y1[e] = max(i, j)
        return @inbounds y2[e] = min(i, j)
    end
    @eval @inline _lset2!(y1::V, y2, h, i, j, ::Val{$D}, e, adj) where {V <: AbstractVector{Tuple{Tuple{Int, Int}, Int}}} =
        @inbounds y1[e] = ((max(i, j), min(i, j)), e)
end

# ── the probe ────────────────────────────────────────────────────────────────
# A term with more variables than this is evaluated through its `Compressor`: the
# packed Hessian that every operation carries grows with the square.
const _LOCAL_HESSIAN_MAX = 7
const _LOCAL_JACOBIAN_MAX = 16

# the map of a tree as a type, `missing` when it has a node this file does not cover
Base.@nospecializeinfer function _lmap!(vars, @nospecialize(n))
    if n isa Var
        k = findfirst(v -> v === n.i, vars)
        k === nothing && (push!(vars, n.i); k = length(vars))
        return Val{k}
    elseif n isa Node1
        a = _lmap!(vars, n.inner)
        return a === missing ? missing : a === Nothing ? Nothing : Tuple{a}
    elseif n isa Node2
        a = _lmap!(vars, n.inner1)
        b = _lmap!(vars, n.inner2)
        (a === missing || b === missing) && return missing
        return a === Nothing && b === Nothing ? Nothing : Tuple{a, b}
    elseif n isa Union{Real, Constant, Null, DataIndexed, DataSource, ParameterNode, ArgLeaf, Val}
        return Nothing
    end
    return missing
end

# `(comp1, o1step, comp2, o2step)`, with `nothing` for a map that does not apply
Base.@nospecializeinfer function _local_maps(::Type{T}, @nospecialize(f)) where {T}
    vars = Any[]
    f = f isa Pair ? f.second : f
    S = _lmap!(vars, f)
    N = length(vars)
    (S === missing || S === Nothing) && return nothing, 0, nothing, 0
    m = LocalMap{N, S}()
    N <= _LOCAL_HESSIAN_MAX || return (N <= _LOCAL_JACOBIAN_MAX ? m : nothing), N, nothing, 0
    t = _number(f, S)(Identity(), SecondAdjointNodeSource(LocalVector{N}(NaNSource{T}())), NaNSource{T}())
    return m, N, m, count(h -> !(h isa _Z), t.h)
end
