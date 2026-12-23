# The sums of `src/reductions.jl` as KernelAbstractions kernels: the plans moved to the
# device, a `@kernel` around each shared body, and the launches. Included in
# ExaModelsKernelAbstractions.

import ExaModels: GROUPSIZE, SegPlan, ObjPlan, RowPlan, RowBlock
import ExaModels: _Gather, _GatherIndex, _RowSpmv, _ColSpmv, _ColSySpmv, _RowValue, _segterm, _segput!, _rowterm

# the barrier the shared bodies call
@inline _sync() = @synchronize()

# ---- Segmented reductions -------------------------------------------------------
#
# Several callbacks reduce a list of values sorted by output index: the objective
# gradient, the products J*v, J'*v and H*v, and the programs of buffered subexpressions.

# `conv` moves a host vector to the device. Built once, when the model is built.
_seg_table(conv, x0, ptr::Vector{Int}) = ExaModels.place(conv, n -> similar(x0, n), SegPlan(ptr))
_seg_plan(backend, x0, ptr) = _seg_table(v -> ExaModels.convert_array(v, backend), x0, Array(ptr))

@kernel seg_short!(y, @Const(op), @Const(ptr), @Const(short), args) =
    ExaModels._seg_short!(y, op, ptr, short, args, @index(Global))
@kernel function seg_range!(partial, @Const(op), @Const(gstart), @Const(gstop), args)
    mem = @localmem eltype(partial) (GROUPSIZE,)
    ExaModels._seg_range!(partial, op, gstart, gstop, args, @index(Group, Linear), @index(Local, Linear), mem, _sync)
end
@kernel seg_finish!(y, @Const(op), @Const(ptr), @Const(long), @Const(kptr), @Const(partial), args) =
    ExaModels._seg_finish!(y, op, ptr, long, kptr, partial, args, @index(Global))

function _seg_reduce!(backend, y, op, plan::SegPlan, args::Tuple)
    isempty(plan.short) || seg_short!(backend)(y, op, plan.ptr, plan.short, args; ndrange = length(plan.short))
    if !isempty(plan.long)
        seg_range!(backend, GROUPSIZE)(plan.partial, op, plan.gstart, plan.gstop, args; ndrange = length(plan.gstart) * GROUPSIZE)
        seg_finish!(backend)(y, op, plan.ptr, plan.long, plan.kptr, plan.partial, args; ndrange = length(plan.long))
    end
    return y
end
# y[key] += the sum of the terms of each segment of the sorted list `coord`
_seg_reduce!(backend, y, op, plan::SegPlan, coord, V, x) = _seg_reduce!(backend, y, op, plan, (coord, V, x))
# the same where output entry s is the s-th segment itself
_seg_reduce_index!(backend, y, plan::SegPlan, coord, V) = _seg_reduce!(backend, y, _GatherIndex(), plan, (coord, V, nothing))

# ---- Constraint rows with several terms ------------------------------------------
#
# The terms that `add_con!` adds to constraint rows, and those of a block whose pairs do
# not map one to one onto its rows (`add_con(c, 1 => ... for i in 1:4)`), are evaluated in
# row order and summed per row as the row plan says. The blocks' data stays where it is, so
# Jacobian and Hessian coordinates keep their order.

@kernel ker_conrows!(r, @Const(f), @Const(itr), @Const(dims)) =
    @inbounds r[@index(Global)] = ExaModels.offset0(f, itr, @index(Global), dims)
# the row of every term of `con`, read from the device
function _term_rows(backend, x0, con)
    n = length(con.itr)
    r = similar(x0, Int, n)
    n > 0 && ker_conrows!(backend)(r, con.f, con.itr, ExaModels._constraint_dims(con); ndrange = n)
    return Array(r)
end
_row_plan(backend, x0, cons) = ExaModels.place(
    v -> ExaModels.convert_array(v, backend), n -> similar(x0, n),
    RowPlan(cons, con -> _term_rows(backend, x0, con)),
)

@kernel row_short!(partial, @Const(op), @Const(f), @Const(itr), @Const(perm), args, @Const(poff)) =
    ExaModels._row_short!(partial, op, f, itr, perm, args, poff, @index(Global))
@kernel function row_range!(partial, @Const(op), @Const(f), @Const(itr), @Const(perm), @Const(gstart), @Const(gstop), args, @Const(poff))
    mem = @localmem eltype(partial) (GROUPSIZE,)
    ExaModels._row_range!(partial, op, f, itr, perm, gstart, gstop, args, poff, @index(Group, Linear), @index(Local, Linear), mem, _sync)
end
@kernel row_reset!(y, @Const(rows)) = ExaModels._row_reset!(y, rows, @index(Global))
@kernel row_finish!(y, @Const(partial), @Const(perm), @Const(ptr), @Const(rows)) =
    ExaModels._row_finish!(y, partial, perm, ptr, rows, @index(Global))

_row_terms!(backend, partial, op, ::Nothing, con, args) = nothing
function _row_terms!(backend, partial, op, b::RowBlock, con, args)
    b.nshort > 0 && row_short!(backend)(partial, op, con.f, con.itr, b.perm, args, b.poff; ndrange = b.nshort)
    ng = length(b.gstart)
    ng > 0 && row_range!(backend, GROUPSIZE)(
        partial, op, con.f, con.itr, b.perm, b.gstart, b.gstop, args, b.poff + b.nshort; ndrange = ng * GROUPSIZE,
    )
    return nothing
end
_all_row_terms!(backend, partial, op, ::Tuple{}, ::Tuple{}, args) = nothing
function _all_row_terms!(backend, partial, op, (b, bs...), (con, cons...), args)
    _row_terms!(backend, partial, op, b, con, args)
    return _all_row_terms!(backend, partial, op, bs, cons, args)
end
function _all_row_terms!(backend, partial, op, bs::Vector{Any}, cons::_LongTuple, args)
    blocks = Any[cons...]
    for i in length(blocks):-1:1
        _row_terms!(backend, partial, op, bs[i], blocks[i], args)
    end
    return nothing
end

# y[row] += the sum of the terms the plan has for each row
function _row_sums!(backend, y, op, plan::RowPlan, cons, args)
    isempty(plan.reset) || row_reset!(backend)(y, plan.reset; ndrange = length(plan.reset))
    isempty(plan.rows) && return y
    _all_row_terms!(backend, plan.partial, op, plan.blocks, cons, args)
    row_finish!(backend)(y, plan.partial, plan.perm, plan.ptr, plan.rows; ndrange = length(plan.rows))
    return y
end

# ---- Fused Jacobian-vector product -------------------------------------------------
#
# J*v without forming the Jacobian: a term's contribution to its row is its directional
# derivative ∇termᵀv, read off the reverse-mode graph (the same local partials `grpass`
# uses) without writing any coordinate. A constraint row writes its value directly;
# rows with several terms are summed with the row plan of `cons!`. The first
# `jprod` compiles one kernel per constraint block (`kerjv` or `row_short!`/`row_range!`) in
# addition to the `kerj` kernels that `jac_coord!` and `jtprod` use, so its first-call
# latency grows with the number of block types.

@inline _gdot(::Union{ExaModels.AdjointNull, ExaModels.DataIndexed, Real}, v, adj) = zero(adj)
@inline _gdot(d::ExaModels.AdjointNode1, v, adj) = _gdot(d.inner, v, ExaModels._amul(adj, d.y))
@inline _gdot(d::ExaModels.AdjointNode2, v, adj) =
    _gdot(d.inner1, v, ExaModels._amul(adj, d.y1)) + _gdot(d.inner2, v, ExaModels._amul(adj, d.y2))
@inline _gdot(d::ExaModels.AdjointNodeVar, v, adj) = @inbounds adj * v[d.i]

@kernel function kerjv(Jv, @Const(f), @Const(itr), @Const(x), @Const(θ), @Const(v))
    I = @index(Global)
    @inbounds Jv[ExaModels.offset0(f, itr, I)] =
        _gdot(f(itr[I], ExaModels.AdjointNodeSource(x), θ), v, one(eltype(Jv)))
end
struct _RowJv end                           # ∇termᵀv
@inline _rowterm(::_RowJv, f, el, (x, θ, v)) = _gdot(f(el, ExaModels.AdjointNodeSource(x), θ), v, one(eltype(v)))

_jv_block!(backend, Jv, con, x, θ, v) = nothing
function _jv_block!(backend, Jv, con::ExaModels.Constraint, x, θ, v)
    isempty(con.itr) && return nothing
    kerjv(backend)(Jv, con.f, con.itr, x, θ, v; ndrange = length(con.itr))
    return nothing
end
_jv_rows!(backend, Jv, ::Tuple{}, x, θ, v) = nothing
function _jv_rows!(backend, Jv, (con, cons...), x, θ, v)
    _jv_rows!(backend, Jv, cons, x, θ, v)
    return _jv_block!(backend, Jv, con, x, θ, v)
end
function _jv_rows!(backend, Jv, cons::_LongTuple, x, θ, v)
    blocks = Any[cons...]
    for i in length(blocks):-1:1
        _jv_block!(backend, Jv, blocks[i], x, θ, v)
    end
    return nothing
end

# Jv = J(x) * v for the SIMD constraints (rows of oracles are not touched)
function _jprod_fused!(backend, Jv, plan::RowPlan, cons, x, θ, v)
    _jv_rows!(backend, Jv, cons, x, θ, v)
    return _row_sums!(backend, Jv, _RowJv(), plan, cons, (x, θ, v))
end

# ---- Fused objective ---------------------------------------------------------------
#
# Each work item evaluates one term and each workgroup sums its terms, so no buffer with one
# entry per term is written; one more workgroup adds these sums.

_obj_plan(x0, objs) = ExaModels.place(n -> similar(x0, n), ObjPlan(objs))

@kernel function obj_range!(partial, @Const(f), @Const(itr), @Const(x), @Const(θ), @Const(n), @Const(poff))
    mem = @localmem eltype(partial) (GROUPSIZE,)
    ExaModels._obj_range!(partial, f, itr, x, θ, n, poff, @index(Global), @index(Group, Linear), @index(Local, Linear), mem, _sync)
end
@kernel function obj_finish!(out, @Const(partial), @Const(n))
    mem = @localmem eltype(out) (GROUPSIZE,)
    ExaModels._obj_finish!(out, partial, n, @index(Local, Linear), mem, _sync)
end

function _obj_block!(backend, partial, poff, o, x, θ)
    n = length(o.itr)
    n == 0 && return nothing
    obj_range!(backend, GROUPSIZE)(partial, o.f, o.itr, x, θ, n, poff; ndrange = ExaModels._npartials(n) * GROUPSIZE)
    return nothing
end
_obj_fused!(backend, partial, ::Tuple{}, ::Tuple{}, x, θ) = nothing
function _obj_fused!(backend, partial, (p, ps...), (o, os...), x, θ)
    _obj_block!(backend, partial, p, o, x, θ)
    return _obj_fused!(backend, partial, ps, os, x, θ)
end
function _obj_fused!(backend, partial, ps::Vector{Int}, os::_LongTuple, x, θ)
    blocks = Any[os...]
    for i in length(blocks):-1:1
        _obj_block!(backend, partial, ps[i], blocks[i], x, θ)
    end
    return nothing
end

# the SIMD part of the objective at `x`
function _obj_sum(m, x)
    p = m.ext.objplan
    p.n == 0 && return zero(eltype(p.partial))
    backend = m.ext.backend
    _obj_fused!(backend, p.partial, p.poff, m.objs, x, m.θ)
    obj_finish!(backend, GROUPSIZE)(p.out, p.partial, p.n; ndrange = GROUPSIZE)
    return Array(p.out)[1]
end
