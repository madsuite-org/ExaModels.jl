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

# `nothing` when the outputs cannot be evaluated together: a node local.jl does not cover
# or too many variables. Per output: a `SIMDFunction` that gives its row, its tree, and the
# dimensions of its constraint. The offsets are left at zero.
Base.@nospecializeinfer function _multi_head(::Type{T}, @nospecialize(rows), @nospecialize(terms), @nospecialize(dims)) where {T}
    vars = Any[]
    maps = Any[_lmap!(vars, t) for t in terms]
    N = length(vars)
    (any(m -> m === missing, maps) || N == 0 || N > _LOCAL_HESSIAN_MAX) && return nothing
    s = Sharing(vars)
    foreach(t -> _scount!(s, t), terms)
    trees = map(t -> _srewrite!(s, t), terms)
    h = MultiHead(rows, dims, trees, Tuple(s.defs), Tuple(vars), LocalMap{N, Nothing}(), 0, 0, 0, 0)
    x = ntuple(_ -> T(NaN), N)
    g = _mgradients(h, Identity(), x, NaNSource{T}())
    H = _mhessian(h, Identity(), x, NaNSource{T}(), map(_ -> T(NaN), rows))
    return _mset(h, 0, 0, sum(t -> count(v -> !(v isa _Z), t), g), count(v -> !(v isa _Z), H))
end
_row_function(f, o0) = SIMDFunction(f, nothing, nothing, o0, 0, 0, 0, 0)
_mset(h::MultiHead, o...) = MultiHead(h.f, h.dims, h.trees, h.shared, h.index, h.map, o...)

function _add_multi!(c::ExaCore{T}, probe::Tuple, itr, tag) where {T}
    all(p -> p isa ConAugPair, probe) || error(
        "add_con! with several outputs requires a tuple of `constraint[idx] + expr` in the generator body"
    )
    fs = map(p -> replace_T(T, p), probe)
    targets = map(p -> p.con, probe)
    # the search is not type stable: not with concrete storage
    h = c.cons isa Tuple ? nothing :
        _multi_head(T, map((f, con) -> _row_function(f, offset0(con, 0)), fs, targets), map(last, fs), map(_constraint_dims, targets))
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

# ── grouping blocks when the model is built ──────────────────────────────────
# Constraint blocks over the same iterator whose terms have the same variables, such as the
# flows and the thermal limits of a branch, become one block with several outputs. The rows
# of the constraints stay where they are; the Jacobian and Hessian entries of the remaining
# blocks move up, and those of the groups follow them.

# a block that can be an output: its function, its term, its iterator, its dimensions
_output(b, backend) = nothing
_output(b::ConstraintAugmentation, backend) =
    b.f.f isa Pair ? (; f = b.f, term = b.f.f.second, itr = b.itr, dims = b.dims) : nothing
_output(b::Constraint, backend) = b.f.f isa Pair ? nothing : (; f = b.f, term = b.f.f, itr = b.itr, dims = b.size)
_output(b::Constraint{F, I}, backend) where {F, I <: _MergedItr} = nothing
function _output(b::Constraint{F, I}, backend) where {F, I <: SegmentedItr}
    s = b.itr
    length(s.segs) == 1 || return nothing      # already one kernel for many blocks
    seg = s.segs[1]
    f = _plain_function(b, seg)
    return (; f, term = f.f, itr = convert_array(seg.itr, backend), dims = seg.dims)
end
_same_iterator(a, b) = a === b || (typeof(a) === typeof(b) && Base.size(a) == Base.size(b) && _host_array(a) == _host_array(b))
_subset(a, b) = all(v -> any(w -> w === v, b), a)

const _MAX_OUTPUTS = 8      # of a group: a bound on the registers of its kernel

# the groups: numbers of their blocks, outputs, heads
function _groups(::Type{T}, blocks, backend) where {T}
    left = Tuple{Int, Any, Vector{Any}}[]
    for i in reverse(eachindex(blocks))        # blocks are stored newest first
        b = blocks[i]
        _blocktag(b) === nothing || continue
        q = _output(b, backend)
        (q === nothing || q.f.o2step == 0 || !(q.itr isa AbstractArray) || isempty(q.itr)) && continue
        vars = Any[]
        _lmap!(vars, q.term) === missing || length(vars) > _LOCAL_HESSIAN_MAX || push!(left, (i, q, vars))
    end
    sort!(left; by = l -> length(l[3]), rev = true, alg = Base.Sort.MergeSort)      # stable
    groups = Any[]
    while length(left) > 1
        l = popfirst!(left)
        who = typeof(left)()
        push!(who, l)
        for m in left
            length(who) < _MAX_OUTPUTS && _subset(m[3], l[3]) && _same_iterator(m[2].itr, l[2].itr) && push!(who, m)
        end
        length(who) > 1 || continue
        sort!(who; by = first, rev = true)
        rows = Tuple(_row_function(m[2].f.f isa Pair ? m[2].f.f : nothing, m[2].f.o0) for m in who)
        h = _multi_head(T, rows, Tuple(m[2].term for m in who), Tuple(m[2].dims for m in who))
        # worth it if the Hessian gets smaller
        (h === nothing || h.o2step >= sum(m -> m[2].f.o2step, who)) && continue
        push!(groups, (who, h))
        filter!(m -> !any(w -> w[1] == m[1], who), left)
    end
    return groups
end

# offset `o` after the ranges (start, length) in `gone` are taken out
_moved(o, gone) = o - sum(r -> r[1] < o ? r[2] : 0, gone; init = 0)
_move(f::SIMDFunction, m1, m2) = SIMDFunction(f.f, f.comp1, f.comp2, f.o0, m1(f.o1), m2(f.o2), f.o1step, f.o2step)
_move(s::SegmentedItr, m1, m2) = typeof(s)(
    s.rep, map(g -> typeof(g)(g.itr, g.o0, m1(g.o1), m2(g.o2), g.iv, g.fv, g.comp1, g.comp2, g.o1step, g.o2step, g.dims), s.segs),
    s.offs, s.seglen,
)
_move(s::MergedRows, m1, m2) = typeof(s)(
    s.rep, map(r -> typeof(r)(r.o0, m1(r.o1), m2(r.o2), r.iv, r.fv, r.d, r.comp1, r.comp2), s.rows)
)
_move(itr, m1, m2) = itr
_move(b::Objective, m1, m2, ma) = Objective(_move(b.f, identity, m2), _move(b.itr, identity, m2))
_move(b::Constraint, m1, m2, ma) = Constraint(_move(b.f, m1, m2), _move(b.itr, m1, m2), b.offset, b.size, b.tag)
_move(b::ConstraintAugmentation, m1, m2, ma) = ConstraintAugmentation(_move(b.f, m1, m2), b.itr, ma(b.oa), b.dims, b.tag)
_move(b::MultiAugmentation, m1, m2, ma) =
    MultiAugmentation(_mset(b.f, m1(b.f.o1), m2(b.f.o2), b.f.o1step, b.f.o2step), b.itr, ma(b.oa), b.tag)

# not type stable; a core with concrete storage shares entries instead (below)
function _group_constraints(c::ExaCore{T}) where {T}
    isempty(c.subexprs) || return c
    blocks = Any[c.cons...]
    groups = _groups(T, blocks, c.backend)
    isempty(groups) && return c
    gone1, gone2, gonea = (Tuple{Int, Int}[] for _ in 1:3)
    out = blocks
    for (who, _) in groups, (i, q, _) in who
        n = length(q.itr)
        push!(gone1, (q.f.o1, n * q.f.o1step))
        push!(gone2, (q.f.o2, n * q.f.o2step))
        b = blocks[i]
        if b isa ConstraintAugmentation
            push!(gonea, (b.oa, n))
            out[i] = nothing
        else            # its rows start from zero
            out[i] = Constraint(_simdfunction(T, zero(T), q.f.o0, 0, 0), q.itr, q.f.o0, b.size, b.tag)
        end
    end
    m1, m2, ma = map(g -> (o -> _moved(o, g)), (gone1, gone2, gonea))
    out = Any[_move(b, m1, m2, ma) for b in out if b !== nothing]
    nnzj, nnzh, nconaug = map((t, g) -> t - sum(last, g; init = 0), (c.nnzj, c.nnzh, c.nconaug), (gone1, gone2, gonea))
    for (who, h) in groups
        itr = who[1][2].itr
        n = length(itr)
        pushfirst!(out, MultiAugmentation(_mset(h, nnzj, nnzh, h.o1step, h.o2step), itr, nconaug, nothing))
        nnzj += n * h.o1step
        nnzh += n * h.o2step
        nconaug += n * length(who)
    end
    return ExaCore(c; nnzj, nnzh, nconaug, obj = map(b -> _move(b, m1, m2, ma), Tuple(c.obj)), cons = Tuple(out))
end

# ── concrete storage: one Hessian for the terms over one iterator ────────────
# The type of a model with concrete storage must follow from the types of its blocks
# (`juliac --trim=safe`), but which variables two terms share depends on the values of their
# indices. So the blocks stay as they are, in number and in type, and only numbers change:
# the terms over one iterator store their Hessians in the same entries, those of the union
# of their patterns. Each adds to them, as `hess_coord!` with a `Compressor` always does.
# Everything here is compiled ahead of time with the model, so it has to infer. A recipe
# stores its blocks unmerged (merge.jl) and must give the same entries in the same order, so
# the terms are taken in the order they were added, and what goes together follows from them
# and not from how they are stored.

# a term of a constraint block: the block itself, or a segment of a family (merge.jl)
struct HessianPart
    block::Int
    seg::Int
    n::Int                  # elements
    o2::Int
    o2step::Int
    pairs::Vector{Any}      # the two index nodes of every contribution to the Hessian, in order
    itr::Any                # the elements, on the host
    elements::Int           # number of these elements: parts with the same ones have the same
    tree::Any               # type of the term, `nothing` for an augmentation
end

# number of contributions per element, `Val(0)` for a block that keeps its entries
@inline _contributions(b) = Val(0)
@inline _contributions(b::Union{Constraint, ConstraintAugmentation}) = _contributions(b.f.comp2, _blocktag(b), b.itr)
@inline _contributions(b::Constraint{F}) where {F <: SIMDFunction{<:Pair}} = Val(0)     # rows can repeat
@inline _contributions(b::Constraint{F, I}) where {F, I <: MergedRows} = Val(0)
@inline _contributions(b::Constraint{F, I}) where {F <: SIMDFunction{<:Pair}, I <: MergedRows} = Val(0)
@inline _contributions(c, tag, itr) = Val(0)
@inline _contributions(::Compressor{NTuple{N, Int}}, ::Nothing, ::AbstractArray) where {N} = Val(N)
@inline _contributions(::Compressor{Tuple{}}, ::Nothing, ::AbstractArray) = Val(0)

_hessian_parts!(parts, ::Type{T}, b, k, ::Val{0}) where {T} = nothing
function _hessian_parts!(parts, ::Type{T}, b, k, ::Val) where {T}
    return _hessian_part!(parts, T, b.f, b.itr, k, 1, _tree_type(b))
end
function _hessian_parts!(parts, ::Type{T}, b::Constraint{F, I}, k, ::Val) where {T, F, I <: SegmentedItr}
    for j in eachindex(b.itr.segs)
        seg = b.itr.segs[j]
        f = _plain_function(b, seg)
        _hessian_part!(parts, T, f, seg.itr, k, j, typeof(f.f))
    end
    return nothing
end
_hessian_parts!(parts, ::Type{T}, b::Constraint{F, I}, k, ::Val{0}) where {T, F, I <: SegmentedItr} = nothing
@inline _tree_type(b::Constraint) = typeof(b.f.f)
@inline _tree_type(b) = nothing
function _hessian_part!(parts, ::Type{T}, f, itr, k, j, tree) where {T}
    (isempty(itr) || f.o2step == 0) && return nothing
    e = _host_elements(itr)
    part = HessianPart(k, j, length(itr), f.o2, f.o2step, _hessian_probe(T, f.f)[2], e, _elements_number(parts, e), tree)
    at = length(parts) + 1
    while at > 1 && parts[at - 1].o2 > part.o2      # in the order of their entries
        at -= 1
    end
    insert!(parts, at, part)
    return nothing
end

_host_elements(itr) = itr
_host_elements(itr::Union{DenseArray, AbstractRange}) = _host_array(itr)
# compiled once per type of iterator
function _elements_number(parts, itr::I) where {I}
    new = 1
    for q in parts
        other = q.itr
        other isa I && _same_elements(itr, other) && return q.elements
        new = max(new, q.elements + 1)
    end
    return new
end
_same_elements(a, b) = a === b
function _same_elements(a::A, b::A) where {A <: Array}
    a === b && return true
    (isbitstype(eltype(A)) && Base.size(a) == Base.size(b)) || return false
    for i in eachindex(a, b)
        @inbounds a[i] === b[i] || return false
    end
    return true
end

# lead[p]: the first part that part p goes together with. Two constraints with one type of
# term do not: they can be in one family, and a kernel runs all of a family at the same time.
function _part_leads(parts)
    lead = collect(eachindex(parts))
    for p in eachindex(parts), l in 1:(p - 1)
        (lead[p] == p && lead[l] == l && parts[l].elements == parts[p].elements) || continue
        free = true
        for q in l:(p - 1)
            lead[q] == l && parts[p].tree !== nothing && parts[q].tree === parts[p].tree && (free = false)
        end
        free && (lead[p] = l)
    end
    return lead
end

# the block with its parts written to `slots` of the entries that start at `starts`
_shared_block(b, k, parts, starts, steps, slots, ::Val{0}) = b
function _shared_block(b, k, parts, starts, steps, slots, n::Val)
    for p in eachindex(parts)
        parts[p].block == k && steps[p] > 0 || continue
        f = b.f
        return _with_function(b, SIMDFunction(f.f, f.comp1, _compressor(slots[p], n), f.o0, f.o1, starts[p], f.o1step, steps[p]))
    end
    return b
end
function _shared_block(b::Constraint{F, I}, k, parts, starts, steps, slots, n::Val) where {F, I <: SegmentedItr}
    s = b.itr
    segs = copy(s.segs)
    for p in eachindex(parts)
        parts[p].block == k && steps[p] > 0 || continue
        g = segs[parts[p].seg]
        segs[parts[p].seg] = typeof(g)(
            g.itr, g.o0, g.o1, starts[p], g.iv, g.fv, g.comp1, _compressor(slots[p], n), g.o1step, steps[p], g.dims,
        )
    end
    return Constraint(b.f, typeof(s)(s.rep, segs, s.offs, s.seglen), b.offset, b.size, b.tag)
end
_shared_block(b::Constraint{F, I}, k, parts, starts, steps, slots, ::Val{0}) where {F, I <: SegmentedItr} = b
@inline _compressor(slots, ::Val{N}) where {N} = Compressor(ntuple(i -> slots[i], Val(N)))
_with_function(b::Constraint, f) = Constraint(f, b.itr, b.offset, b.size, b.tag)
_with_function(b::ConstraintAugmentation, f) = ConstraintAugmentation(f, b.itr, b.oa, b.dims, b.tag)

# the slots of the parts under `l`, and the number of entries; (i, j) and (j, i) are one
function _shared_slots!(slots, parts, lead, l)
    is, js = Any[], Any[]
    for p in eachindex(parts)
        lead[p] == l || continue
        for q in parts[p].pairs
            i, j = q::Tuple{Any, Any}
            at = 0
            for e in eachindex(is)
                if (is[e] === i && js[e] === j) || (is[e] === j && js[e] === i)
                    at = e
                    break
                end
            end
            if at == 0
                push!(is, i)
                push!(js, j)
                at = length(is)
            end
            push!(slots[p], at)
        end
    end
    return length(is)
end

function _share_hessian(c::ExaCore{T}) where {T}
    c.subexprs isa Tuple{} || return c
    numbers = ntuple(identity, Val(length(c.cons)))
    parts = HessianPart[]
    map((k, b) -> _hessian_parts!(parts, T, b, k, _contributions(b)), numbers, c.cons)
    P, lead = length(parts), _part_leads(parts)
    # per part: where its entries start, how many per element (0: as before), its slots
    starts, steps, slots = zeros(Int, P), zeros(Int, P), Vector{Int}[Int[] for _ in 1:P]
    gone = Tuple{Int, Int}[]
    for l in 1:P
        lead[l] == l || continue
        before = 0
        for p in l:P
            lead[p] == l && (before += parts[p].o2step)
        end
        before > parts[l].o2step || continue        # alone
        n = _shared_slots!(slots, parts, lead, l)
        n < before || continue                      # nothing in common
        for p in l:P
            lead[p] == l || continue
            steps[p] = n
            push!(gone, (parts[p].o2, parts[p].n * parts[p].o2step))
        end
    end
    isempty(gone) && return c
    # the entries of the other blocks move up, and the shared ones follow them
    nnzh = c.nnzh
    for g in gone
        nnzh -= g[2]
    end
    for l in 1:P
        (lead[l] == l && steps[l] > 0) || continue
        for p in l:P
            lead[p] == l && (starts[p] = nnzh)
        end
        nnzh += parts[l].n * steps[l]
    end
    m2 = o -> _moved(o, gone)
    obj = map(b -> _move(b, identity, m2, identity), c.obj)
    cons = map(
        (k, b) -> _shared_block(_move(b, identity, m2, identity), k, parts, starts, steps, slots, _contributions(b)),
        numbers, c.cons,
    )
    return ExaCore(c; nnzh, obj, cons)
end
