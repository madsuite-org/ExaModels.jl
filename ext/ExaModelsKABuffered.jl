# Buffered subexpressions on KernelAbstractions backends.
#
# Every serial sweep of the CPU implementation becomes a segmented-scatter
# kernel: program entries are sorted by destination at model build, segment
# pointers are computed with the same (dstu, ptr) pattern as the gradient reduction,
# and each workitem owns one destination, so no atomics are needed (which also
# keeps Float32-only backends viable).  Tree-evaluation kernels (stage sync,
# stage Jacobian fills, stage Hessian replays) are plain per-element launches
# with slot-exclusive writes.
#
# Seed accumulation differs from the CPU path: device passes write plain
# buffers, so the λ seeds come from a separate weighted first-order pass
# (σ over objectives, y over constraints) scattered from the compressed slots,
# and the μ seeds are scattered from the dead (-j,-j) Hessian slots, which the
# generic buffered-leaf pass methods populate when driven without a HessTarget.

# ── segmented scatter programs ────────────────────────────────────────────────

# Each program carries a segment plan (see ExaModelsKASegmented.jl), so a destination
# with a long segment does not serialize the launch.
struct SegCopy{VI, VT}
    dstu::VI
    src::VI
    plan::SegPlan{VI, VT}
end
struct SegProd{VI, VT}
    dstu::VI
    a::VI
    b::VI
    plan::SegPlan{VI, VT}
end
struct SegProdC{VI, VT}
    dstu::VI
    a::VI
    b::VI
    c::VT
    plan::SegPlan{VI, VT}
end

# Sum-slot curvature μ·∇v∇vᵀ (see `SubexprHess`): one workitem per Hessian
# destination walks the support-table entries that target it and, for each,
# every slot sharing that support.  Per-slot data stays shared with the host
# layout, so device storage scales with the distinct supports, not with the
# number of (slot, pair) contributions.
struct SegRank1{VI, VT}
    dstu::VI         # per destination: its table entries are a segment of `plan`
    a::VI            # per table entry: positions within a slot's segment
    b::VI
    pat::VI          # per table entry: its support table
    pslot_ptr::VI    # per support table: the slots that use it
    pslot::VI
    rk_slot::VI
    rk_ptr::VI
    rk_res::VI
    plan::SegPlan{VI, VT}
end

_seg_isempty(s) = isempty(s.dstu)

_segment_perm(dst::Vector{Int}) = ExaModels.segment_by_dst(dst)

_dev(x0, v::Vector{Int}) = copyto!(similar(x0, Int, length(v)), v)
_dev(x0, v::Vector{T}) where {T <: AbstractFloat} = copyto!(similar(x0, length(v)), v)

_dev_plan(x0, ptr::Vector{Int}) = _seg_table(v -> _dev(x0, v), x0, ptr)

function _seg_copy(x0, dst::Vector{Int}, src::Vector{Int})
    p, dstu, ptr = _segment_perm(dst)
    return SegCopy(_dev(x0, dstu), _dev(x0, src[p]), _dev_plan(x0, ptr))
end
function _seg_prod(x0, dst::Vector{Int}, a::Vector{Int}, b::Vector{Int})
    p, dstu, ptr = _segment_perm(dst)
    return SegProd(_dev(x0, dstu), _dev(x0, a[p]), _dev(x0, b[p]), _dev_plan(x0, ptr))
end
function _seg_prodc(x0, dst::Vector{Int}, a::Vector{Int}, b::Vector{Int}, c::Vector)
    p, dstu, ptr = _segment_perm(dst)
    return SegProdC(
        _dev(x0, dstu), _dev(x0, a[p]), _dev(x0, b[p]), _dev(x0, c[p]), _dev_plan(x0, ptr),
    )
end
function _seg_rank1(x0, sh)
    pat, pslot_ptr, pslot = ExaModels.rank1_tables(sh)
    p, dstu, ptr = _segment_perm(sh.pat_dst)
    return SegRank1(
        _dev(x0, dstu), _dev(x0, sh.pat_a[p]), _dev(x0, sh.pat_b[p]),
        _dev(x0, pat[p]), _dev(x0, pslot_ptr), _dev(x0, pslot),
        _dev(x0, sh.rk_slot), _dev(x0, sh.rk_ptr), _dev(x0, sh.rk_res),
        _dev_plan(x0, ptr),
    )
end

# The programs as segmented reductions; `args` starts with the destinations.
struct _SegCopyOp end                       # y[dstu[d]] += Σ S[src]
@inline _segterm(::_SegCopyOp, l, (dstu, src, S)) = @inbounds S[src[l]]
struct _SegProdOp end                       # y[dstu[d]] += Σ A[a] * B[b]
@inline _segterm(::_SegProdOp, l, (dstu, a, b, A, B)) = @inbounds A[a[l]] * B[b[l]]
struct _SegProdCOp end                      # y[dstu[d]] += Σ c * A[a] * B[b]
@inline _segterm(::_SegProdCOp, l, (dstu, a, b, c, A, B)) = @inbounds c[l] * A[a[l]] * B[b[l]]
struct _SegRank1Op end
@inline function _segterm(::_SegRank1Op, l, (dstu, a, b, pat, pslot_ptr, pslot, rk_slot, rk_ptr, rk_res, res, abuf2))
    acc = zero(eltype(res))
    @inbounds begin
        q = pat[l]
        ea = a[l]
        eb = b[l]
        for t in pslot_ptr[q]:(pslot_ptr[q + 1] - 1)
            k = pslot[t]
            μ = abuf2[rk_slot[k]]
            base = rk_ptr[k] - 1
            v = μ * res[rk_res[base + ea]] * res[rk_res[base + eb]]
            acc += ifelse(iszero(μ), zero(v), v)
        end
    end
    return acc
end
const _ScatterOp = Union{_SegCopyOp, _SegProdOp, _SegProdCOp, _SegRank1Op}
@inline _segput!(::_ScatterOp, y, s, ptr, acc, args) = @inbounds y[first(args)[s]] += acc

function _run!(backend, s::SegRank1, y, res, abuf2)
    _seg_isempty(s) && return true
    return _seg_reduce!(
        backend, y, _SegRank1Op(), s.plan,
        (s.dstu, s.a, s.b, s.pat, s.pslot_ptr, s.pslot, s.rk_slot, s.rk_ptr, s.rk_res, res, abuf2),
    )
end
function _run!(backend, s::SegCopy, y, S)
    _seg_isempty(s) && return true
    return _seg_reduce!(backend, y, _SegCopyOp(), s.plan, (s.dstu, s.src, S))
end
function _run!(backend, s::SegProd, y, A, B)
    _seg_isempty(s) && return true
    return _seg_reduce!(backend, y, _SegProdOp(), s.plan, (s.dstu, s.a, s.b, A, B))
end
function _run!(backend, s::SegProdC, y, A, B)
    _seg_isempty(s) && return true
    return _seg_reduce!(backend, y, _SegProdCOp(), s.plan, (s.dstu, s.a, s.b, s.c, A, B))
end

# ── per-element stage kernels ─────────────────────────────────────────────────

@kernel function ksync(θ, @Const(f), @Const(itr), @Const(x), @Const(off))
    I = @index(Global)
    @inbounds θ[off + I] = f(itr[I], x, θ)
end

# Sum-stage sync: slot s is its initial value plus its CSR segment (sources are strictly
# older θ slots or variables).
struct _SumStageOp end
@inline function _segterm(::_SumStageOp, m, (src, w, x, θ, init, off))
    return @inbounds src[m] > 0 ? w[m] * x[src[m]] : w[m] * θ[-src[m]]
end
@inline _segput!(::_SumStageOp, θ, s, ptr, acc, (src, w, x, θo, init, off)) = @inbounds θ[off + s] = init[s] + acc

@kernel function kstagej(y1, @Const(f), @Const(itr), @Const(x), @Const(θ), @Const(o1base))
    I = @index(Global)
    @inbounds ExaModels.jrpass(
        f(itr[I], ExaModels.AdjointNodeSource(x), θ),
        f.comp1,
        0,
        y1,
        nothing,
        o1base + (I - 1) * f.o1step,
        0,
        one(eltype(y1)),
    )
end

@kernel function kstageh(y1, @Const(f), @Const(itr), @Const(x), @Const(θ), @Const(λ), @Const(μ), @Const(θoff), @Const(o2base))
    I = @index(Global)
    @inbounds ExaModels.hrpass(
        f(itr[I], ExaModels.SecondAdjointNodeSource(x), θ),
        f.comp2,
        y1,
        nothing,
        o2base + (I - 1) * f.o2step,
        0,
        λ[θoff + I],
        μ[θoff + I],
    )
end

# first-order constraint pass with per-row adjoints (λ seeds from y)
@kernel function kerjs(y1, @Const(f), @Const(itr), @Const(x), @Const(θ), @Const(adjs), @Const(dims))
    I = @index(Global)
    @inbounds ExaModels.jrpass(
        f(itr[I], ExaModels.AdjointNodeSource(x), θ),
        f.comp1,
        ExaModels.offset0(f, itr, I, dims),
        y1,
        nothing,
        ExaModels.offset1(f, I),
        0,
        adjs[ExaModels.offset0(f, itr, I, dims)],
    )
end

_lamgrad!(backend, y, ::Tuple{}, x, θ, w) = nothing
function _lamgrad!(backend, y, (obj, objs...), x, θ, w)
    _lamgrad!(backend, y, objs, x, θ, w)
    return _lamgrad1!(backend, y, obj, x, θ, w)
end
# long block tuples walk by loop, not recursion (see _LongTuple in nlp.jl)
function _lamgrad!(backend, y, objs::ExaModels._LongTuple, x, θ, w)
    blocks = Any[objs...]
    for i in length(blocks):-1:1
        _lamgrad1!(backend, y, blocks[i], x, θ, w)
    end
    return nothing
end
# a merged objective's gradient offsets live in its elements
function _lamgrad1!(backend, y, obj, x, θ, w)
    isempty(obj.itr) && return nothing
    return kerg(backend)(y, obj.f, obj.itr, x, θ, w; ndrange = length(obj.itr))
end
function _lamgrad1!(backend, y, obj::ExaModels.Objective{F, I}, x, θ, w) where
    {F, I <: AbstractVector{<:ExaModels.MergedRow}}
    isempty(obj.itr) && return nothing
    return ExaModels.sgradient!(backend, y, obj, x, θ, w)
end

_lamjac!(backend, y, ::Tuple{}, x, θ, yv) = nothing
function _lamjac!(backend, y, (con, cons...), x, θ, yv)
    _lamjac!(backend, y, cons, x, θ, yv)
    return _lamjac1!(backend, y, con, x, θ, yv)
end
function _lamjac!(backend, y, cons::ExaModels._LongTuple, x, θ, yv)
    blocks = Any[cons...]
    for i in length(blocks):-1:1
        _lamjac1!(backend, y, blocks[i], x, θ, yv)
    end
    return nothing
end
# Every plain block kind: `Constraint` and `ConstraintAugmentation` (what `add_con!`
# produces; augmentations are stored plain on every backend). Both keep their
# nonzero base in the SIMDFunction's affine fields and `offset0` dispatches on
# the augmentation's Pair head, so one kernel covers them. There is deliberately
# no `= nothing` fallback: a block that seeded no λ would drop the
# (∂c/∂s)·∇²s term of its rows from the device Hessian.
function _lamjac1!(backend, y, con, x, θ, yv)
    isempty(con.itr) && return nothing
    return kerjs(backend)(y, con.f, con.itr, x, θ, yv, ExaModels._constraint_dims(con); ndrange = length(con.itr))
end
# a merged block's row/nonzero offsets and compressors live in its MergedRow
# elements, not in the SIMDFunction's affine fields (f.o1 == 0 there): the
# generic kerjs would write its nonzeros into the first n * o1step slots of
# cons_ext, on top of whatever block owns them. Same pattern as `kerj_m`.
function _lamjac1!(backend, y, con::ExaModels.Constraint{F, I}, x, θ, yv) where
    {F, I <: AbstractVector{<:ExaModels.MergedRow}}
    isempty(con.itr) && return nothing
    return kerjs_m(backend)(y, con.f, con.itr, x, θ, yv; ndrange = length(con.itr))
end
@kernel function kerjs_m(y1, @Const(f), @Const(itr), @Const(x), @Const(θ), @Const(adjs))
    I = @index(Global)
    @inbounds begin
        el = itr[I]
        ExaModels.jrpass(
            f(el, ExaModels.AdjointNodeSource(x), θ),
            el.comp1,
            el.o0,
            y1,
            nothing,
            el.o1,
            0,
            adjs[el.o0],
        )
    end
end

# ── build-time artifact ───────────────────────────────────────────────────────

struct SubexprKA{T, VT <: AbstractVector{T}, VI}
    nvar::Int
    nθ::Int
    # device buffers
    stage_ext::VT
    res::VT
    cons_ext::VT
    hess_ext::VT
    C::VT
    abuf::VT
    abuf2::VT
    y_ext::VT                  # [gradient (nvar); adjoint buffer (nθ)]
    # stage metadata, newest-first (aligned with the stage tuple)
    θoff::Vector{Int}
    o1base::Vector{Int}
    o2base::Vector{Int}
    # segmented programs
    grad_scatter::SegCopy{VI, VT}              # gradbuffer → y_ext (shifted targets)
    grad_chain::Vector{SegProd{VI, VT}}        # per level: y_ext += y_ext[nvar+row]·stage_ext
    lam_obj::SegCopy{VI, VT}                   # gradbuffer (weighted) → abuf
    lam_con::SegCopy{VI, VT}                   # cons_ext (y-weighted jrpass) → abuf
    lam_chain::Vector{SegProd{VI, VT}}         # per level: abuf += abuf[row]·stage_ext
    mu_cons::SegCopy{VI, VT}                   # consumer dead slots → abuf2
    mu_stage::Vector{SegCopy{VI, VT}}          # per level: stage dead slots → abuf2
    res_copy::Vector{SegCopy{VI, VT}}          # per stage, oldest-first execution
    res_prod::Vector{SegProd{VI, VT}}
    jac_copy::SegCopy{VI, VT}
    jac_prod::SegProd{VI, VT}
    ccopy::Vector{SegCopy{VI, VT}}             # per level (newest-first)
    cmul1::Vector{SegProd{VI, VT}}             # rank-2 phase
    cmul2::Vector{SegProd{VI, VT}}             # rank-1 phase
    amul::Vector{SegProdC{VI, VT}}
    hmul::Vector{SegProdC{VI, VT}}
    rank1::SegRank1{VI, VT}                    # hess += μ·∇v∇vᵀ of sum slots (after the sweep)
    hess_copy::SegCopy{VI, VT}
    hess_vals::VT                          # composed Hessian values (hprod scratch)
    hprod::SegProd{VI, VT}                     # Hv += hess_vals·v over the symmetric COO
    # per stage (aligned with the stage tuple): the chunk plan of a sum stage's slots
    sumplans::Vector{SegPlan{VI, VT}}
end

function ExaModels.build_subexpr_ka(
        c::C,
        sjac,
        shess,
        nvar,
        localrows,
    ) where {T, VT <: AbstractVector{T}, B <: KernelAbstractions.Backend, C <: ExaModels.ExaCore{T, VT, B}}
    sjac === nothing && return nothing
    x0 = c.x0
    stages_h = ExaModels._host_blocks(c.subexprs)
    P = ExaModels.subexpr_programs(
        T, stages_h, ExaModels._host_blocks(c.obj), ExaModels._host_blocks(c.cons),
        nvar, length(c.θ), c.nnzg, c.nnzj, c.nnzh, sjac, shess, localrows,
    )
    cp(q) = _seg_copy(x0, q.dst, q.src)
    pr(q) = _seg_prod(x0, q.dst, q.a, q.b)
    prc(q) = _seg_prodc(x0, q.dst, q.a, q.b, q.c)
    VI = typeof(similar(x0, Int, 0))
    VC = typeof(similar(x0, 0))
    return SubexprKA(
        P.nvar,
        P.nθ,
        similar(x0, P.n_stage_ext),
        similar(x0, P.n_res),
        similar(x0, P.n_cons_ext),
        similar(x0, P.n_hess_ext),
        similar(x0, P.n_C),
        similar(x0, P.nθ),
        similar(x0, P.nθ),
        similar(x0, P.nvar + P.nθ),
        P.θoff,
        P.o1base,
        P.o2base,
        cp(P.grad_scatter),
        SegProd{VI, VT}[pr(q) for q in P.grad_chain],
        cp(P.lam_obj),
        cp(P.lam_con),
        SegProd{VI, VT}[pr(q) for q in P.lam_chain],
        cp(P.mu_cons),
        SegCopy{VI, VT}[cp(q) for q in P.mu_stage],
        SegCopy{VI, VT}[cp(q) for q in P.res_copy],
        SegProd{VI, VT}[pr(q) for q in P.res_prod],
        cp(P.jac_copy),
        pr(P.jac_prod),
        SegCopy{VI, VT}[cp(q) for q in P.ccopy],
        SegProd{VI, VT}[pr(q) for q in P.cmul1],
        SegProd{VI, VT}[pr(q) for q in P.cmul2],
        SegProdC{VI, VC}[prc(q) for q in P.amul],
        SegProdC{VI, VC}[prc(q) for q in P.hmul],
        _seg_rank1(x0, shess),
        cp(P.hess_copy),
        similar(x0, length(shess.rows)),
        pr(P.hprod),
        SegPlan{VI, VT}[_sum_plan(x0, s) for s in stages_h],
    )
end

_sum_plan(x0, s) = _dev_plan(x0, [1])
function _sum_plan(x0, s::ExaModels.SubexprSumStage)
    return _dev_plan(x0, collect(s.ptr))
end

# ── drivers ───────────────────────────────────────────────────────────────────

_sync_ka!(backend, ::Tuple{}, ska, i, x, θ) = nothing
function _sync_ka!(backend, stages::Tuple, ska, i, x, θ)
    _sync_ka!(backend, Base.tail(stages), ska, i + 1, x, θ)
    _sync_ka_stage!(backend, first(stages), ska.θoff[i], ska.sumplans[i], x, θ)
    return nothing
end
function _sync_ka_stage!(backend, s::ExaModels.SubexprStage, off, plan, x, θ)
    if !isempty(s.itr)
        ksync(backend)(θ, s.f, s.itr, x, off; ndrange = length(s.itr))
    end
    return nothing
end
function _sync_ka_stage!(backend, s::ExaModels.SubexprSumStage, off, plan::SegPlan, x, θ)
    if s.n > 0
        _seg_reduce!(backend, θ, _SumStageOp(), plan, (s.src, s.w, x, θ, s.init, off))
    end
    return nothing
end

_stagej_ka!(backend, ::Tuple{}, ska, i, x, θ) = nothing
function _stagej_ka!(backend, stages::Tuple, ska, i, x, θ)
    _stagej_ka_stage!(backend, first(stages), ska, ska.o1base[i], x, θ)
    _stagej_ka!(backend, Base.tail(stages), ska, i + 1, x, θ)
    return nothing
end
function _stagej_ka_stage!(backend, s::ExaModels.SubexprStage, ska, o1base, x, θ)
    if !isempty(s.itr)
        kstagej(backend)(ska.stage_ext, s.f, s.itr, x, θ, o1base; ndrange = length(s.itr))
    end
    return nothing
end
# A sum stage's one-level Jacobian values are its constant weights.
function _stagej_ka_stage!(backend, s::ExaModels.SubexprSumStage, ska, o1base, x, θ)
    if !isempty(s.w)
        copyto!(view(ska.stage_ext, (o1base + 1):(o1base + length(s.w))), s.w)
    end
    return nothing
end

function _sync_point_ka!(backend, m, x)
    ska = m.ska
    _sync_ka!(backend, m.subexprs, ska, 1, x, m.θ)
    return nothing
end

function _obj_buffered(m, x)
    _sync_point_ka!(m.ext.backend, m, x)
    return _obj_sum(m, x)
end

function _cons_buffered!(m, x, y)
    _sync_point_ka!(m.ext.backend, m, x)
    _cons_nln!(m.ext.backend, y, m.cons, x, m.θ)
    _conaugs_fused!(m.ext.backend, y, m.ext.augplan, m.cons, x, m.θ)
    return y
end

function _grad_buffered!(m, x, y)
    backend = m.ext.backend
    ska = m.ska
    _sync_point_ka!(backend, m, x)
    fill!(ska.stage_ext, zero(eltype(ska.stage_ext)))
    _stagej_ka!(backend, m.subexprs, ska, 1, x, m.θ)
    fill!(ska.y_ext, zero(eltype(ska.y_ext)))
    gradbuffer = m.ext.gradbuffer
    if !isempty(gradbuffer)
        fill!(gradbuffer, zero(eltype(gradbuffer)))
        _grad!(backend, gradbuffer, m.objs, x, m.θ)
        _run!(backend, ska.grad_scatter, ska.y_ext, gradbuffer)
    end
    for seg in ska.grad_chain          # newest-first
        _run!(backend, seg, ska.y_ext, ska.y_ext, ska.stage_ext)
    end
    copyto!(y, view(ska.y_ext, 1:ska.nvar))
    return y
end

# Stage Jacobians resolved to x-columns; assumes stage_ext is filled.
function _resolve_ka!(backend, ska)
    fill!(ska.res, zero(eltype(ska.res)))
    for i in eachindex(ska.res_copy)   # oldest-first
        _run!(backend, ska.res_copy[i], ska.res, ska.stage_ext)
        _run!(backend, ska.res_prod[i], ska.res, ska.stage_ext, ska.res)
    end
    return nothing
end

function _jac_buffered!(m, x, y)
    backend = m.ext.backend
    ska = m.ska
    _sync_point_ka!(backend, m, x)
    fill!(ska.stage_ext, zero(eltype(ska.stage_ext)))
    _stagej_ka!(backend, m.subexprs, ska, 1, x, m.θ)
    _resolve_ka!(backend, ska)
    fill!(ska.cons_ext, zero(eltype(ska.cons_ext)))
    _jac_coord!(backend, ska.cons_ext, m.cons, x, m.θ)
    fill!(y, zero(eltype(y)))
    _run!(backend, ska.jac_copy, y, ska.cons_ext)
    _run!(backend, ska.jac_prod, y, ska.cons_ext, ska.res)
    return y
end

_stageh_ka!(backend, ::Tuple{}, ska, i, x, θ) = nothing
function _stageh_ka!(backend, stages::Tuple, ska, i, x, θ)
    _stageh_ka_stage!(backend, first(stages), ska, i, x, θ)
    _run!(backend, ska.mu_stage[i], ska.abuf2, ska.hess_ext)
    _run!(backend, ska.lam_chain[i], ska.abuf, ska.abuf, ska.stage_ext)
    _run!(backend, ska.ccopy[i], ska.C, ska.hess_ext)
    _run!(backend, ska.cmul1[i], ska.C, ska.C, ska.stage_ext)
    _run!(backend, ska.cmul2[i], ska.C, ska.C, ska.stage_ext)
    _run!(backend, ska.amul[i], ska.abuf2, ska.C, ska.stage_ext)
    _stageh_ka!(backend, Base.tail(stages), ska, i + 1, x, θ)
    return nothing
end
function _stageh_ka_stage!(backend, s::ExaModels.SubexprStage, ska, i, x, θ)
    if !isempty(s.itr)
        kstageh(backend)(
            ska.hess_ext,
            s.f,
            s.itr,
            x,
            θ,
            ska.abuf,
            ska.abuf2,
            ska.θoff[i],
            ska.o2base[i];
            ndrange = length(s.itr),
        )
    end
    return nothing
end
# A sum stage replays nothing: its λ chain is the (localrows-driven)
# lam_chain program of this level, and its μ side is the rank-1 program.
_stageh_ka_stage!(backend, s::ExaModels.SubexprSumStage, ska, i, x, θ) = nothing

function _stageh_hmul!(backend, ska, hess)
    for seg in ska.hmul
        _run!(backend, seg, hess, ska.C, ska.stage_ext)
    end
    _run!(backend, ska.rank1, hess, ska.res, ska.abuf2)
    return nothing
end

# Hessian-vector product: compose the Hessian values on the device, then run
# the symmetric COO product against them.
function _hprod_buffered!(m, x, yv, v, Hv, obj_weight)
    backend = m.ext.backend
    ska = m.ska
    _hess_buffered!(m, x, yv, ska.hess_vals, obj_weight)
    fill!(Hv, zero(eltype(Hv)))
    _run!(backend, ska.hprod, Hv, ska.hess_vals, v)
    KernelAbstractions.synchronize(backend)
    return Hv
end

# hprod! for a device model with buffered subexpressions. The model is built
# without a prodhelper (`prod = true` is refused for buffered models), and the
# methods are restricted to an `ExaModel` whose `ska` type parameter is a
# `SubexprKA`, so a model without a buffered stage never reaches them and keeps
# the generic host method in nlp.jl.
function ExaModels.hprod!(
        m::ExaModels.ExaModel{T, VT, E, V, P, O, C, S, R, SE, SJ, SH, SK},
        x::AbstractVector,
        v::AbstractVector,
        Hv::AbstractVector;
        obj_weight = one(eltype(x)),
    ) where {T, VT, E <: KAExtension{T, VT, Nothing}, V, P, O, C, S, R, SE, SJ, SH, SK <: SubexprKA}
    return _hprod_buffered!(m, x, nothing, v, Hv, T(obj_weight))
end
function ExaModels.hprod!(
        m::ExaModels.ExaModel{T, VT, E, V, P, O, C, S, R, SE, SJ, SH, SK},
        x::AbstractVector,
        y::AbstractVector,
        v::AbstractVector,
        Hv::AbstractVector;
        obj_weight = one(eltype(x)),
    ) where {T, VT, E <: KAExtension{T, VT, Nothing}, V, P, O, C, S, R, SE, SJ, SH, SK <: SubexprKA}
    return _hprod_buffered!(m, x, y, v, Hv, T(obj_weight))
end

function _hess_buffered!(m, x, yv, hess, obj_weight)
    backend = m.ext.backend
    ska = m.ska
    _sync_point_ka!(backend, m, x)
    fill!(ska.stage_ext, zero(eltype(ska.stage_ext)))
    _stagej_ka!(backend, m.subexprs, ska, 1, x, m.θ)
    if !_seg_isempty(ska.rank1)
        _resolve_ka!(backend, ska)
    end
    # λ seeds
    fill!(ska.abuf, zero(eltype(ska.abuf)))
    gradbuffer = m.ext.gradbuffer
    if !isempty(gradbuffer)
        fill!(gradbuffer, zero(eltype(gradbuffer)))
        _lamgrad!(backend, gradbuffer, m.objs, x, m.θ, obj_weight)
        _run!(backend, ska.lam_obj, ska.abuf, gradbuffer)
    end
    if yv !== nothing
        fill!(ska.cons_ext, zero(eltype(ska.cons_ext)))
        _lamjac!(backend, ska.cons_ext, m.cons, x, m.θ, yv)
        _run!(backend, ska.lam_con, ska.abuf, ska.cons_ext)
    end
    # extended-space entries + μ seeds from the consumer segment
    fill!(ska.abuf2, zero(eltype(ska.abuf2)))
    fill!(ska.hess_ext, zero(eltype(ska.hess_ext)))
    fill!(ska.C, zero(eltype(ska.C)))
    fill!(hess, zero(eltype(hess)))
    _obj_hess_coord!(backend, ska.hess_ext, m.objs, x, m.θ, obj_weight)
    yv === nothing || _con_hess_coord!(backend, ska.hess_ext, m.cons, x, m.θ, yv)
    _run!(backend, ska.mu_cons, ska.abuf2, ska.hess_ext)
    # interleaved replays + per-level elimination, newest first
    _stageh_ka!(backend, m.subexprs, ska, 1, x, m.θ)
    _stageh_hmul!(backend, ska, hess)
    _run!(backend, ska.hess_copy, hess, ska.hess_ext)
    KernelAbstractions.synchronize(backend)
    return hess
end
