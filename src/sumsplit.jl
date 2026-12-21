# ── Sums at a linear position ────────────────────────────────────────────────
#
# A sum inside an expression is evaluated and differentiated by code that grows
# with its number of terms. A row that depends on the sum linearly does not need
# the sum inside it:
#
#     g(i) = r(i) + sum(t_j(i) for j in 1:M)
#
# is the block `r(i)` plus terms added to its rows afterwards, which is what an
# augmentation does. The terms of one sum have one tree type and differ only in
# the numbers at their leaves, the case the family merge already handles: the
# leaves are hoisted into slots (`_shoist`, merge.jl) and all the terms become one
# block over (row, term) pairs. The code compiled for it is that of a single
# term.
#
# The linear region is read from the tree's type, as the Hessian pass reads its
# linear nodes: from the root, `+`, `-`, and a `*` or `/` whose other operand
# holds no sum are passed through (a factor moves into the terms, `a * sum(t) ==
# sum(a * t)`), and every sum met on the way is split out. Below the first other
# node the walk stops, and a sum there stays in the expression, evaluated as a
# `SumNode`. Everything is dispatch on the tree, so it infers, and concrete
# storage and `juliac --trim=safe` split the same way as dynamic storage.
#
# The terms are produced by calling the sum's own function for each value of its
# variable (`LazySum`) or by reading the children of a `SumNode` whose children
# have one type, so the variable is a number while a term is built, as it always
# was. A split is given up, and the tree kept whole, when a term cannot be
# hoisted (a subexpression reference, a product node) and when the core or the
# row iterator waits for an argument.

# does the type hold a sum at all? An expression without one pays nothing.
Base.@assume_effects :foldable _has_sum(::Type{<:SumNode}) = true
Base.@assume_effects :foldable _has_sum(::Type{<:LazySum}) = true
Base.@assume_effects :foldable _has_sum(::Type{Node1{F, I}}) where {F, I} = _has_sum(I)
Base.@assume_effects :foldable _has_sum(::Type{Node2{F, I1, I2}}) where {F, I1, I2} = _has_sum(I1) || _has_sum(I2)
_has_sum(::Type) = false

# is there a sum in the linear region below a node of this type?
Base.@assume_effects :foldable _linsum(::Type{<:LazySum}) = true
Base.@assume_effects :foldable _linsum(::Type{SumNode{NTuple{N, U}}}) where {N, U} = true
_linsum(::Type{SumNode{Tuple{}}}) = false
Base.@assume_effects :foldable _linsum(::Type{Node1{typeof(-), I}}) where {I} = _linsum(I)
Base.@assume_effects :foldable _linsum(::Type{Node2{typeof(+), I1, I2}}) where {I1, I2} = _linsum(I1) || _linsum(I2)
Base.@assume_effects :foldable _linsum(::Type{Node2{typeof(-), I1, I2}}) where {I1, I2} = _linsum(I1) || _linsum(I2)
Base.@assume_effects :foldable _linsum(::Type{Node2{typeof(*), I1, I2}}) where {I1, I2} =
    (_linsum(I1) && !_has_sum(I2)) || (_linsum(I2) && !_has_sum(I1))
Base.@assume_effects :foldable _linsum(::Type{Node2{typeof(/), I1, I2}}) where {I1, I2} = _linsum(I1) && !_has_sum(I2)
_linsum(::Type) = false

# Two walks over the linear region, each a tuple-returning dispatch recursion
# whose argument gets smaller at every step, which is what lets them infer.
#
# `_rest(t)`: the addends outside every sum, as a tuple of trees.
# `_terms(t)`: for every position a summed term can come from, a vector of the
# terms found there, as a tuple of vectors.
#
# A sign or a factor above a node is applied to what the walk below it returned.
@inline _rest(t::N) where {N} = _rest(Val(_linsum(N)), t)
@inline _rest(::Val{false}, t) = (t,)
@inline _rest(::Val{true}, t::Union{LazySum, SumNode}) = ()
@inline _rest(::Val{true}, t::Node1{typeof(-)}) = map(-, _rest(t.inner))
@inline _rest(::Val{true}, t::Node2{typeof(+)}) = (_rest(t.inner1)..., _rest(t.inner2)...)
@inline _rest(::Val{true}, t::Node2{typeof(-)}) = (_rest(t.inner1)..., map(-, _rest(t.inner2))...)
@inline _rest(::Val{true}, t::Node2{typeof(*), I1, I2}) where {I1, I2} = _rest_factor(Val(_linsum(I1)), t)
@inline _rest_factor(::Val{true}, t) = map(_TimesRight(t.inner2), _rest(t.inner1))
@inline _rest_factor(::Val{false}, t) = map(_TimesLeft(t.inner1), _rest(t.inner2))
@inline _rest(::Val{true}, t::Node2{typeof(/)}) = map(_Over(t.inner2), _rest(t.inner1))

# a factor or divisor applied to every addend or term below it
struct _TimesRight{B}
    b::B
end
struct _TimesLeft{A}
    a::A
end
struct _Over{B}
    b::B
end
struct _ToEltype{T} end
@inline (w::_TimesRight)(u) = u * w.b
@inline (w::_TimesLeft)(u) = w.a * u
@inline (w::_Over)(u) = u / w.b
@inline (::_ToEltype{T})(u) where {T} = replace_T(T, u)
# `f` on every term of every group
@inline _each(f, groups::Tuple) = map(g -> map(f, g), groups)

# A term is itself walked, so that a sum nested in a sum is split with it. Written
# as one function, `_terms` would call itself on what the sum's function returns, a
# type inference cannot see getting smaller, and the result would not infer. So
# each level of nesting has its own copy of the walk, and at the last one a term
# is taken whole: `_terms` splits sums nested up to `_SUM_DEPTH` deep.
const _SUM_DEPTH = 3
@inline _all_terms_0(t) = ([t],)
for k in 1:_SUM_DEPTH
    terms, factor = Symbol(:_terms_, k), Symbol(:_terms_factor_, k)
    allterms, below = Symbol(:_all_terms_, k), Symbol(:_all_terms_, k - 1)
    range, tuple = Symbol(:_range_terms_, k), Symbol(:_tuple_terms_, k)
    @eval begin
        @inline $terms(t::N) where {N} = $terms(Val(_linsum(N)), t)
        @inline $terms(::Val{false}, t) = ()
        @inline $terms(::Val{true}, t::LazySum{F, Val{r}}) where {F, r} = $range(Val(isempty(r)), t.f, r)
        # a range held as a value (dynamic storage): its emptiness is known at run time only
        @inline $terms(::Val{true}, t::LazySum) = isempty(t.r) ? () : $range(Val(false), t.f, t.r)
        @inline $terms(::Val{true}, t::SumNode) = $tuple(t.inners)
        @inline $terms(::Val{true}, t::Node1{typeof(-)}) = _each(-, $terms(t.inner))
        @inline $terms(::Val{true}, t::Node2{typeof(+)}) = ($terms(t.inner1)..., $terms(t.inner2)...)
        @inline $terms(::Val{true}, t::Node2{typeof(-)}) = ($terms(t.inner1)..., _each(-, $terms(t.inner2))...)
        @inline $terms(::Val{true}, t::Node2{typeof(*), I1, I2}) where {I1, I2} = $factor(Val(_linsum(I1)), t)
        @inline $factor(::Val{true}, t) = _each(_TimesRight(t.inner2), $terms(t.inner1))
        @inline $factor(::Val{false}, t) = _each(_TimesLeft(t.inner1), $terms(t.inner2))
        @inline $terms(::Val{true}, t::Node2{typeof(/)}) = _each(_Over(t.inner2), $terms(t.inner1))

        # every term below one child of a sum: its own addends, each a one-element
        # vector, and the terms of the sums nested in it
        @inline $allterms(t) = (map(u -> [u], _rest(t))..., $terms(t)...)
        # the terms of a lazy sum: its function is called for each value of the range
        @inline $range(::Val{true}, f, r) = ()
        function $range(::Val{false}, f, r)
            acc = $below(f(first(r)))
            for j in Iterators.drop(r, 1)
                _append_all!(acc, $below(f(j)))
            end
            return acc
        end
        # the terms of a `SumNode` whose children have one type
        function $tuple(inners::NTuple{N, U}) where {N, U}
            acc = $below(inners[1])
            for j in 2:N
                _append_all!(acc, $below(inners[j]))
            end
            return acc
        end
    end
end
@eval const _terms = $(Symbol(:_terms_, _SUM_DEPTH))

@inline _append_all!(::Tuple{}, ::Tuple{}) = nothing
@inline function _append_all!(a::Tuple, b::Tuple)
    Base.append!(first(a), first(b))
    return _append_all!(Base.tail(a), Base.tail(b))
end

# can every group be hoisted?
@inline _groups_ok(::Tuple{}) = Val(true)
@inline _groups_ok(g::Tuple) = _groups_ok(Val(_hoistable(eltype(first(g)))), Base.tail(g))
@inline _groups_ok(::Val{true}, rest) = _groups_ok(rest)
@inline _groups_ok(::Val{false}, rest) = Val(false)
Base.@assume_effects :foldable _hoistable(::Type{U}) where {U} = U <: AbstractNode && _mergeable(U)

# the block of what is left of the row: the addends outside the sums
@inline _rest_tree(::Type{T}, ::Tuple{}) where {T} = zero(T)
@inline _rest_tree(::Type{T}, r::Tuple) where {T} = _unlazy(reduce(+, r))

# The rows of one group's block: `(row, 0, 0, iv, fv, d)` for every row element `d`
# of the block the sum came from and every term. The positions are those of a
# `MergedRow` (merge.jl), which is where a hoisted tree reads its slots and data.
function _sum_rows(::Type{T}, group::Vector{U}, rows) where {T, U}
    ivs = [_siv(u) for u in group]
    fvs = [_sfv(T, u) for u in group]
    return vec([(r, 0, 0, ivs[k], fvs[k], d) for (r, d) in enumerate(rows), k in eachindex(group)])
end

# Is the block over `pars` split? Decided from the types: a core that takes no
# argument, with nothing deferred in it or in the iterator.
@inline _sum_split(c::ExaCore, pars, ::Type{N}) where {N} = _sum_split(Val(_linsum(N)), getfield(c, :nargs), c, pars)
@inline _sum_split(::Val{true}, ::Val{0}, c, pars) = _not(_anyarg(pars, c.ncon, c.nobj, c.nconaug, c.nnzg, c.nnzj, c.nnzh))
@inline _sum_split(linear, nargs, c, pars) = Val(false)
@inline _not(::Val{B}) where {B} = Val(!B)

# `add_con` for a tree with a sum in its linear region: the row's own block, then
# one augmentation per group of terms
@inline function _add_con_split(c::ExaCore{T}, tree, pars, dims, start, lcon, ucon, name, tag) where {T}
    groups = _each(_ToEltype{T}(), _terms(tree))
    return _add_con_split(_groups_ok(groups), c, tree, groups, pars, dims, start, lcon, ucon, name, tag)
end
@inline function _add_con_split(::Val{false}, c::ExaCore{T}, tree, groups, pars, dims, start, lcon, ucon, name, tag) where {T}
    f = _block_simdfunction(c.cons, T, _unlazy_in(c.cons, tree), c.ncon, c.nnzj, c.nnzh)
    return _add_con_route(c.cons, c, f, pars, dims, start, lcon, ucon, name, tag)
end
@inline function _add_con_split(::Val{true}, c::ExaCore{T}, tree, groups, pars, dims, start, lcon, ucon, name, tag) where {T}
    rest = _rest_tree(T, _rest(tree))
    f = _block_simdfunction(c.cons, T, rest, c.ncon, c.nnzj, c.nnzh)
    c, con = _add_con_route(c.cons, c, f, pars, dims, start, lcon, ucon, name, tag)
    return _add_sum_augs(c, con, groups, collect(pars), tag), con
end
@inline _add_sum_augs(c::ExaCore, con, ::Tuple{}, rows, tag) = c
@inline _add_sum_augs(c::ExaCore, con, groups::Tuple, rows, tag) =
    _add_sum_augs(_add_sum_aug(c, con, first(groups), rows, tag), con, Base.tail(groups), rows, tag)
function _add_sum_aug(c::ExaCore{T}, con, group::Vector, rows, tag) where {T}
    tree = first(_stree(first(group), 0, 0))   # a group holds at least one term
    f = _block_simdfunction(c.cons, T, DataIndexed(DataSource(), 1) => tree, offset0(con, 0), c.nnzj, c.nnzh)
    c, _ = _add_aug_route(c.cons, c, f, _sum_rows(T, group, rows), _constraint_dims(con), tag)
    return c
end

# `add_obj` likewise; the handle returned is that of the first block added
@inline function _add_obj_split(c::ExaCore{T}, tree, pars, name) where {T}
    groups = _each(_ToEltype{T}(), _terms(tree))
    return _add_obj_split(_groups_ok(groups), c, tree, groups, pars, name)
end
@inline function _add_obj_split(::Val{false}, c::ExaCore{T}, tree, groups, pars, name) where {T}
    f = _block_simdfunction(c.obj, T, _unlazy_in(c.obj, tree), c.nobj, c.nnzg, c.nnzh)
    return _add_obj_route(c.obj, c, f, pars, name)
end
@inline function _add_obj_split(::Val{true}, c::ExaCore{T}, tree, groups, pars, name) where {T}
    return _add_obj_rest(c, _rest(tree), groups, pars, name)
end
# every part of the body is under a sum: the first group's block carries the name
@inline function _add_obj_rest(c::ExaCore{T}, ::Tuple{}, groups::Tuple, pars, name) where {T}
    rows = collect(pars)
    c, obj = _add_sum_obj(c, first(groups), rows, name)
    return _add_sum_objs(c, Base.tail(groups), rows), obj
end
@inline function _add_obj_rest(c::ExaCore{T}, rest::Tuple, groups::Tuple, pars, name) where {T}
    f = _block_simdfunction(c.obj, T, _rest_tree(T, rest), c.nobj, c.nnzg, c.nnzh)
    c, obj = _add_obj_route(c.obj, c, f, pars, name)
    return _add_sum_objs(c, groups, collect(pars)), obj
end
@inline _add_sum_objs(c, ::Tuple{}, rows) = c
@inline _add_sum_objs(c, groups::Tuple, rows) =
    _add_sum_objs(first(_add_sum_obj(c, first(groups), rows, nothing)), Base.tail(groups), rows)
function _add_sum_obj(c::ExaCore{T}, group::Vector, rows, name) where {T}
    tree = first(_stree(first(group), 0, 0))
    f = _block_simdfunction(c.obj, T, tree, c.nobj, c.nnzg, c.nnzh)
    return _add_obj_route(c.obj, c, f, _sum_rows(T, group, rows), name)
end

_sum_range(::Val{r}) where {r} = r
_sum_range(r) = r

# How a lazy sum written by a macro holds its range: as a value in dynamic storage,
# where nothing has to be inferred from it, and as `Val(range)` in concrete storage.
@inline _sum_key(c, r) = Val(r)
@inline _sum_key(c::ExaCore{T, VT, B, S, V, P, O, C}, r::UnitRange{Int}) where {T, VT, B, S, V, P, O, C <: Vector{Any}} = r

# A tree that is not split: its lazy sums become `SumNode`s. In dynamic storage this is a
# runtime call, so that the code of a block that is split is not inferred for the
# `SumNode` it never builds.
@inline _unlazy_in(::Tuple, tree) = _unlazy(tree)
@inline _unlazy_in(::Vector{Any}, tree) = _has_sum(typeof(tree)) ? Base.inferencebarrier(_unlazy)(tree) : tree
