# multi.jl: constraint terms with several outputs
#
# `add_con!(c, (g[i] + a, h[j] + b, ...) for ... in itr)` adds one term per output, each to
# its own constraint row. The outputs are evaluated by one thread over the distinct
# variables of all of them (local.jl), so what they have in common is computed once, and
# the Hessian is stored once: the sum of the outputs' Hessians weighted with their
# multipliers.

# When the block is added, the trees of all outputs are searched once for repeated
# sub-expressions. Each of those becomes a definition, evaluated before the outputs, whose
# result (value, gradient and Hessian over the variables of the block) stands wherever the
# sub-expression did. The sine and the cosine of one argument are one definition. This
# search is not type stable; the evaluation, which only follows the types it left, is.

# in the rewritten trees: variable K of the element; result K of the definitions
struct LocalVar{K} <: AbstractNode end
struct SharedRef{K} <: AbstractNode end
struct SinCosDef{I}     # two results, sine and cosine of `inner`
    inner::I
end
# what the rewritten trees are called with instead of `x`: derivatives up to order O
struct LocalPoint{O, N, T, C}
    x::NTuple{N, T}
    shared::C
end
@inline LocalPoint{O}(x::NTuple{N, T}, shared::C) where {O, N, T, C} = LocalPoint{O, N, T, C}(x, shared)
@inline (::SharedRef{K})(i, s::LocalPoint, θ) where {K} = @inbounds s.shared[K]
@inline (n::Null{V})(i, s::LocalPoint{O, N, T}, θ) where {V <: Real, O, N, T} = T(n.value)
@inline (::LocalVar{K})(i, s::LocalPoint{0}, θ) where {K} = s.x[K]
@inline (::LocalVar{K})(i, s::LocalPoint{1, N}, θ) where {K, N} = LocalNode1(s.x[K], _unit(Val(K), Val(N)))
@inline (::LocalVar{K})(i, s::LocalPoint{2, N}, θ) where {K, N} =
    LocalNode2(s.x[K], _unit(Val(K), Val(N)), ntuple(k -> _Z(), Val((N * (N + 1)) ÷ 2)))

@inline _define(d, p, s, θ) = (d(p, s, θ),)
@inline _define(d::SinCosDef, p, s, θ) = _sincos(d.inner(p, s, θ))
@inline _sincos(a) = sincos(a)
@inline function _sincos(a::LocalNode1)
    s, c = sincos(a.x)
    return AdjointNode1(sin, s, c, a), AdjointNode1(cos, c, -s, a)
end
@inline function _sincos(a::LocalNode2)
    s, c = sincos(a.x)
    return SecondAdjointNode1(sin, s, c, -s, a), SecondAdjointNode1(cos, c, -s, -c, a)
end
# by the last definition first, so that inference sees the arguments shrink
@inline _definitions(::Tuple{}, ::Val{O}, p, x, θ) where {O} = ()
@inline function _definitions(d::Tuple, o::Val{O}, p, x, θ) where {O}
    r = _definitions(Base.front(d), o, p, x, θ)
    return (r..., _define(last(d), p, LocalPoint{O}(x, r), θ)...)
end

# everything about a block but its data: per output its row (a `SIMDFunction` of the pair)
# and its tree, the definitions, the indices of the variables, the slots of the entries,
# offsets and entries per element
struct MultiHead{F, D, E, S, I, M}
    f::F
    dims::D
    trees::E
    shared::S
    index::I
    map::M
    o1::Int
    o2::Int
    o1step::Int
    o2step::Int
end

"""
    MultiAugmentation

The block that [`add_con!`](@ref) creates for a generator of tuples: every element adds one
term to one constraint row per output.
"""
struct MultiAugmentation{H <: MultiHead, I, T} <: AbstractConstraint
    f::H
    itr::I
    oa::Int
    tag::T
end
Base.show(io::IO, v::MultiAugmentation) =
    print(io, "Constraint Augmentation with $(length(v.f.f)) outputs\n\n  where |I| = $(length(v.itr))\n")

_host_block(b::MultiAugmentation) = MultiAugmentation(b.f, _host_array(b.itr), b.oa, b.tag)
_spread_block(b::MultiAugmentation) =
    (n = length(b.itr); h = b.f; MultiAugmentation(MultiHead(h.f, h.dims, h.trees, h.shared, h.index, _spread(h.map, n), h.o1, h.o2, 1, 1), b.itr, b.oa, b.tag))
@inline _iter_to_backend(b::MultiAugmentation, backend) =
    MultiAugmentation(b.f, convert_array(b.itr, backend), b.oa, b.tag)

# ── evaluation of one element ────────────────────────────────────────────────
@inline _mrows(::Tuple{}, ::Tuple{}, itr, i) = ()
@inline _mrows(f::Tuple, d::Tuple, itr, i) =
    (offset0(first(f), itr, i, first(d)), _mrows(Base.tail(f), Base.tail(d), itr, i)...)
@inline _mindices(h::MultiHead, p) = map(n -> (@inline; _index(n, p)), h.index)
@inline function _mresults(o::Val{O}, h::MultiHead, p, x, θ) where {O}
    s = LocalPoint{O}(x, _definitions(h.shared, o, p, x, θ))
    return _meach(h.trees, p, s, θ)
end
# written out: a closure for `map` is not always inlined, and a kernel then passes the results through memory
@inline _meach(::Tuple{}, p, s, θ) = ()
@inline _meach(t::Tuple, p, s, θ) = (first(t)(p, s, θ), _meach(Base.tail(t), p, s, θ)...)
@inline _mload(x, c) = map(i -> (@inline; @inbounds x[i]), c)
@inline _mvalues(h::MultiHead, p, x, θ) = _mresults(Val(0), h, p, _mload(x, _mindices(h, p)), θ)
# an output without variables is a plain number
@inline _mg(::Val{N}, t::LocalNode1) where {N} = t.g
@inline _mg(::Val{N}, t) where {N} = ntuple(k -> _Z(), Val(N))
@inline _mh(::Val{N}, t::LocalNode2) where {N} = t.h
@inline _mh(::Val{N}, t) where {N} = ntuple(k -> _Z(), Val((N * (N + 1)) ÷ 2))

# x: the variables of the element
@inline _mgradients(h::MultiHead, p, x::NTuple{N, Any}, θ) where {N} =
    map(t -> (@inline; _mg(Val(N), t)), _mresults(Val(1), h, p, x, θ))
@inline _mhessian(h::MultiHead, p, x::NTuple{N, Any}, θ, w) where {N} =
    _msum(w, map(t -> (@inline; _mh(Val(N), t)), _mresults(Val(2), h, p, x, θ)))
@inline _msum(w::Tuple{Any}, h::Tuple{Any}) = _lscale(w[1], h[1])
@inline _msum(w::Tuple, h::Tuple) = _lsum(_lscale(first(w), first(h)), _msum(Base.tail(w), Base.tail(h)))
@inline _mweights(adj, r) = map(_ -> adj, r)
@inline _mweights(adj::AbstractVector, r) = map(k -> (@inline; @inbounds adj[k]), r)

@inline _mput1!(y1, y2, ::Tuple{}, c, m, r, o1, adj, e) = nothing
@inline _mput1!(y1, y2, g::Tuple, c, m, r, o1, adj, e) =
    _mput1!(y1, y2, Base.tail(g), c, m, Base.tail(r), o1, adj, _mrow1!(y1, y2, first(g), c, m, first(r), o1, adj, e))
@inline _mrow1!(y1, y2, ::Tuple{}, ::Tuple{}, m, r, o1, adj, e) = e
@inline _mrow1!(y1, y2, g::Tuple{_Z, Vararg}, c, m, r, o1, adj, e) =
    _mrow1!(y1, y2, Base.tail(g), Base.tail(c), m, r, o1, adj, e)
@inline function _mrow1!(y1, y2, g::Tuple, c, m, r, o1, adj, e)
    _lset1!(y1, y2, first(g), first(c), r, _slot(m, o1, e), adj)
    return _mrow1!(y1, y2, Base.tail(g), Base.tail(c), m, r, o1, adj, e + 1)
end

@inline function _mjac!(y1, y2, h::MultiHead, itr, i, x, θ, adj)
    p = @inbounds itr[i]
    c = _mindices(h, p)
    return _mput1!(
        y1, y2, _mgradients(h, p, _mload(x, c), θ), c, h.map, _mrows(h.f, h.dims, itr, i),
        h.o1 + h.o1step * (i - 1), adj, 1,
    )
end
@inline function _mhess!(y1, y2, h::MultiHead, itr, i, x, θ, adj)
    p = @inbounds itr[i]
    w = _mweights(adj, _mrows(h.f, h.dims, itr, i))
    c = _mindices(h, p)
    return _lput2!(
        y1, y2, _mhessian(h, p, _mload(x, c), θ, w), c, h.map, h.o2 + h.o2step * (i - 1), _U(),
    )
end
# derivative of every output in the direction v
@inline function _mdirectional(h::MultiHead, p, x, θ, v)
    c = _mindices(h, p)
    return map(g -> (@inline; _mdot(g, c, v)), _mgradients(h, p, _mload(x, c), θ))
end
@inline _mdot(::Tuple{}, ::Tuple{}, v) = zero(eltype(v))
@inline _mdot(g::Tuple{_Z, Vararg}, c, v) = _mdot(Base.tail(g), Base.tail(c), v)
@inline _mdot(g::Tuple, c, v) = _lmul(first(g), @inbounds v[first(c)]) + _mdot(Base.tail(g), Base.tail(c), v)

# ── loops on the host ────────────────────────────────────────────────────────
@inline function _cons_rows!(g, con::MultiAugmentation, x, θ)
    h = con.f
    for i in eachindex(con.itr)
        map(
            (r, v) -> (@inbounds g[r] += v; nothing),
            _mrows(h.f, h.dims, con.itr, i), _mvalues(h, (@inbounds con.itr[i]), x, θ),
        )
    end
    return nothing
end
function sjacobian!(y1, y2, f::MultiAugmentation, x, θ, adj)
    for i in eachindex(f.itr)
        _mjac!(y1, y2, f.f, f.itr, i, x, θ, adj)
    end
    return nothing
end
_mhessloop!(y1, y2, f, x, θ, adj) = foreach(i -> _mhess!(y1, y2, f.f, f.itr, i, x, θ, adj), eachindex(f.itr))
shessian!(y1, y2, f::MultiAugmentation, x, θ, adj1, adj2) = _mhessloop!(y1, y2, f, x, θ, adj1)
shessian!(y1, y2, f::MultiAugmentation, x, θ, adj1::V, adj2) where {V <: AbstractVector} = _mhessloop!(y1, y2, f, x, θ, adj1)

# ── adding a block ───────────────────────────────────────────────────────────
# the trees with variables and repeated sub-expressions replaced
struct Sharing
    vars::Vector{Any}           # index nodes
    uses::IdDict{Any, Int}      # of every operation, by the operations and outputs above it
    ref::IdDict{Any, Any}       # what stands for an operation (sines and cosines: for their argument)
    defs::Vector{Any}
    n::Base.RefValue{Int}       # results so far
end
Sharing(vars) = Sharing(vars, IdDict(), IdDict(), Any[], Ref(0))
_strig(n) = n isa Node1{typeof(sin)} || n isa Node1{typeof(cos)}
_skey(n) = _strig(n) ? (Node1{typeof(sincos), typeof(n.inner)}(n.inner)) : n
_swapped(n) = n isa Node2{typeof(-)} ? Node2{typeof(-), typeof(n.inner2), typeof(n.inner1)}(n.inner2, n.inner1) : nothing
Base.@nospecializeinfer function _scount!(s::Sharing, @nospecialize(n))
    n isa Union{Node1, Node2} || return nothing
    k = _skey(n)
    u = s.uses[k] = get(s.uses, k, 0) + 1
    u == 1 || return nothing
    n isa Node1 ? _scount!(s, n.inner) : (_scount!(s, n.inner1); _scount!(s, n.inner2))
    return nothing
end
_push!(s::Sharing, d, k) = (push!(s.defs, d); r = s.n[] + 1; s.n[] += k; r)
Base.@nospecializeinfer function _srewrite!(s::Sharing, @nospecialize(n))
    n isa Var && return LocalVar{findfirst(v -> v === n.i, s.vars)}()
    n isa Union{Node1, Node2} || return n
    if _strig(n)
        d = _swapped(n.inner)
        m = d === nothing ? nothing : get(s.ref, Node1{typeof(sincos), typeof(d)}(d), nothing)
        if m !== nothing        # sin(b - a) = -sin(a - b)
            n isa Node1{typeof(cos)} && return SharedRef{m + 1}()
            return Node1{typeof(-), SharedRef{m}}(SharedRef{m}())
        end
        m = get!(() -> _push!(s, SinCosDef(_srewrite!(s, n.inner)), 2), s.ref, _skey(n))
        return n isa Node1{typeof(sin)} ? SharedRef{m}() : SharedRef{m + 1}()
    end
    haskey(s.ref, n) && return s.ref[n]
    t = if n isa Node1
        a = _srewrite!(s, n.inner)
        _retype(n, a)
    else
        a = _srewrite!(s, n.inner1)
        b = _srewrite!(s, n.inner2)
        _retype(n, a, b)
    end
    s.uses[n] > 1 || return t
    return s.ref[n] = SharedRef{_push!(s, t, 1)}()
end
_retype(::Node1{F}, a::A) where {F, A} = Node1{F, A}(a)
_retype(::Node2{F}, a::A, b::B) where {F, A, B} = Node2{F, A, B}(a, b)

# `nothing` when the outputs cannot be evaluated together: a node local.jl does not cover,
# too many variables, or concrete storage (the search is not type stable)
_multi_head(::Type{T}, cons, fs, c) where {T} = nothing
Base.@nospecializeinfer function _multi_head(::Type{T}, ::Vector{Any}, @nospecialize(fs), c) where {T}
    vars = Any[]
    maps = Any[_lmap!(vars, f.second) for f in fs]
    N = length(vars)
    (any(m -> m === missing, maps) || N == 0 || N > _LOCAL_HESSIAN_MAX) && return nothing
    s = Sharing(vars)
    foreach(f -> _scount!(s, f.second), fs)
    trees = map(f -> _srewrite!(s, f.second), fs)
    f = map((q, con) -> SIMDFunction(q, nothing, nothing, offset0(con, 0), 0, 0, 0, 0), fs, c)
    h = MultiHead(f, map(_constraint_dims, c), trees, Tuple(s.defs), Tuple(vars), LocalMap{N, Nothing}(), 0, 0, 0, 0)
    x = ntuple(_ -> T(NaN), N)
    g = _mgradients(h, Identity(), x, NaNSource{T}())
    H = _mhessian(h, Identity(), x, NaNSource{T}(), map(_ -> T(NaN), f))
    return _mset(h, 0, 0, sum(t -> count(v -> !(v isa _Z), t), g), count(v -> !(v isa _Z), H))
end
_mset(h::MultiHead, o...) = MultiHead(h.f, h.dims, h.trees, h.shared, h.index, h.map, o...)

function _add_multi!(c::ExaCore{T}, probe::Tuple, itr, tag) where {T}
    all(p -> p isa ConAugPair, probe) || error(
        "add_con! with several outputs requires a tuple of `constraint[idx] + expr` in the generator body"
    )
    fs = map(p -> replace_T(T, p), probe)
    targets = map(p -> p.con, probe)
    h = _multi_head(T, c.cons, fs, targets)
    if h === nothing      # one block per output
        out = map(fs, targets) do f, con
            sf = _block_simdfunction(c.cons, T, f, offset0(con, 0), c.nnzj, c.nnzh)
            c, b = _add_aug_route(c.cons, c, sf, itr, _constraint_dims(con), tag)
            b
        end
        return c, out
    end
    n = length(itr)
    h = _mset(h, c.nnzj, c.nnzh, h.o1step, h.o2step)
    b = MultiAugmentation(h, _add_time_iter(itr, c.backend), c.nconaug, tag)
    core = ExaCore(
        c; nconaug = c.nconaug + n * length(fs), nnzj = c.nnzj + n * h.o1step, nnzh = c.nnzh + n * h.o2step,
        cons = _prep(c.cons, b),
    )
    return core, b
end

# f(value, position) for every value: positions at, at + n, at + 2n, ...
@inline _mspread(f, ::Tuple{}, at, n) = nothing
@inline _mspread(f, v::Tuple, at, n) = (f(first(v), at); _mspread(f, Base.tail(v), at + n, n))
