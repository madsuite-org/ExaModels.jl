# multi.jl: constraint terms with several outputs
#
# `add_con!(c, (g[i] + a, h[j] + b, ...) for ... in itr)` adds one term per output, each to
# its own constraint row. The outputs are evaluated by one thread over the distinct
# variables of all of them (local.jl), so what they have in common is computed once, and
# the Hessian is stored once: the sum of the outputs' Hessians weighted with their
# multipliers.

# everything about a block but its data: one `SIMDFunction` per output, the map over the
# variables of all of them, offsets and entries per element
struct MultiHead{F, M, D}
    f::F
    map::M
    dims::D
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
    (n = length(b.itr); h = b.f; MultiAugmentation(MultiHead(h.f, _spread(h.map, n), h.dims, h.o1, h.o2, 1, 1), b.itr, b.oa, b.tag))
@inline _iter_to_backend(b::MultiAugmentation, backend) =
    MultiAugmentation(b.f, convert_array(b.itr, backend), b.oa, b.tag)

# ── evaluation of one element ────────────────────────────────────────────────
@inline _mrows(::Tuple{}, ::Tuple{}, itr, i) = ()
@inline _mrows(f::Tuple, d::Tuple, itr, i) =
    (offset0(first(f), itr, i, first(d)), _mrows(Base.tail(f), Base.tail(d), itr, i)...)
@inline _mvalues(::Tuple{}, p, x, θ) = ()
@inline _mvalues(f::Tuple, p, x, θ) = (_ltree(first(f))(p, x, θ), _mvalues(Base.tail(f), p, x, θ)...)
# the outputs over the variables of all of them
@inline _mlocal(::Tuple{}, ::Type{Tuple{}}, p, s, θ) = ()
@inline _mlocal(f::Tuple, ::Type{S}, p, s, θ) where {S} = (
    _number(_ltree(first(f)), Base.tuple_type_head(S))(p, s, θ),
    _mlocal(Base.tail(f), Base.tuple_type_tail(S), p, s, θ)...,
)
@inline _mindices(::Tuple{}, ::Type{Tuple{}}, p, c) = c
@inline _mindices(f::Tuple, ::Type{S}, p, c) where {S} =
    _mindices(Base.tail(f), Base.tuple_type_tail(S), p, _indices(_ltree(first(f)), Base.tuple_type_head(S), p, c))
@inline _mindices(h::MultiHead, ::AbstractLocalMap{N, S}, p) where {N, S} =
    _mindices(h.f, S, p, ntuple(k -> 0, Val(N)))
# an output without variables is a plain number
@inline _mg(::Val{N}, t::LocalNode1) where {N} = t.g
@inline _mg(::Val{N}, t) where {N} = ntuple(k -> _Z(), Val(N))
@inline _mh(::Val{N}, t::LocalNode2) where {N} = t.h
@inline _mh(::Val{N}, t) where {N} = ntuple(k -> _Z(), Val((N * (N + 1)) ÷ 2))

@inline _mgradients(h::MultiHead, ::AbstractLocalMap{N, S}, p, x, θ) where {N, S} =
    map(t -> _mg(Val(N), t), _mlocal(h.f, S, p, AdjointNodeSource(LocalVector{N}(x)), θ))
@inline _mhessian(h::MultiHead, ::AbstractLocalMap{N, S}, p, x, θ, w) where {N, S} =
    _msum(w, map(t -> _mh(Val(N), t), _mlocal(h.f, S, p, SecondAdjointNodeSource(LocalVector{N}(x)), θ)))
@inline _msum(w::Tuple{Any}, h::Tuple{Any}) = _lscale(w[1], h[1])
@inline _msum(w::Tuple, h::Tuple) = _lsum(_lscale(first(w), first(h)), _msum(Base.tail(w), Base.tail(h)))
@inline _mweights(adj, r) = map(_ -> adj, r)
@inline _mweights(adj::AbstractVector, r) = map(k -> (@inbounds adj[k]), r)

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
    return _mput1!(
        y1, y2, _mgradients(h, h.map, p, x, θ), _mindices(h, h.map, p), h.map, _mrows(h.f, h.dims, itr, i),
        h.o1 + h.o1step * (i - 1), adj, 1,
    )
end
@inline function _mhess!(y1, y2, h::MultiHead, itr, i, x, θ, adj)
    p = @inbounds itr[i]
    w = _mweights(adj, _mrows(h.f, h.dims, itr, i))
    return _lput2!(
        y1, y2, _mhessian(h, h.map, p, x, θ, w), _mindices(h, h.map, p), h.map, h.o2 + h.o2step * (i - 1), _U(),
    )
end
# derivative of every output in the direction v
@inline function _mdirectional(h::MultiHead, p, x, θ, v)
    c = _mindices(h, h.map, p)
    return map(g -> _mdot(g, c, v), _mgradients(h, h.map, p, x, θ))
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
            _mrows(h.f, h.dims, con.itr, i), _mvalues(h.f, (@inbounds con.itr[i]), x, θ),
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
# `nothing` when the outputs cannot be evaluated together: a node local.jl does not cover,
# too many variables, or concrete storage (the numbering is not type stable)
_multi_head(::Type{T}, cons, fs, c) where {T} = nothing
Base.@nospecializeinfer function _multi_head(::Type{T}, ::Vector{Any}, @nospecialize(fs), c) where {T}
    vars = Any[]
    S = Any[_lmap!(vars, f.second) for f in fs]
    N = length(vars)
    (any(s -> s === missing, S) || N == 0 || N > _LOCAL_HESSIAN_MAX) && return nothing
    m = LocalMap{N, Tuple{S...}}()
    f = map((q, con) -> SIMDFunction(q, nothing, nothing, offset0(con, 0), 0, 0, 0, 0), fs, c)
    h = MultiHead(f, m, map(_constraint_dims, c), 0, 0, 0, 0)
    n = NaNSource{T}()
    g = _mgradients(h, m, Identity(), n, n)
    H = _mhessian(h, m, Identity(), n, n, map(_ -> T(NaN), f))
    return MultiHead(f, m, h.dims, 0, 0, sum(t -> count(v -> !(v isa _Z), t), g), count(v -> !(v isa _Z), H))
end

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
    h = MultiHead(h.f, h.map, h.dims, c.nnzj, c.nnzh, h.o1step, h.o2step)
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
