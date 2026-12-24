# Sums of many terms on a device: the objective, the gradient, the constraint rows that
# `add_con!` adds terms to, and the segmented products.
#
# The plans below fix the order in which the terms of every sum are added. They are index
# data built on the host from the model alone, not from the device, and every path that
# evaluates a model on a GPU follows them: the KernelAbstractions extension and the device
# tier of the libraries ExaModelsCompiler builds. The same model then gives the same bits
# on both.
#
# A short segment is summed by one work item, term by term. A long one is cut into ranges,
# each summed by one workgroup (`GROUPSIZE` work items, each adding every `GROUPSIZE`-th
# term, then a tree over the work items), and one work item adds the ranges' sums.

const GROUPSIZE = 256   # work items of a workgroup that sums terms
const SHORTROW = 128    # a segment or row up to this long does not get a workgroup
# The most ranges of one segment: enough to fill a device, while bounding the serial sum of
# their partial sums. A constant, so that a sum does not depend on the device's size.
const MAXGROUPS = 1024

# the ranges (start, stop) of the long segment a:b
function _group_ranges(a::Int, b::Int)
    size = max(GROUPSIZE, cld(b - a + 1, MAXGROUPS))
    return ((st, min(st + size - 1, b)) for st in a:size:b)
end

"""
    SegPlan(ptr)

How the segments `ptr[s]:(ptr[s + 1] - 1)` of a list of terms are summed. `partial` holds
one value per range once the plan is on a device (`place`); on the host it is
`nothing`.
"""
struct SegPlan{VI, VT}
    ptr::VI
    short::VI       # the segments one work item sums
    long::VI        # the segments cut into ranges
    gstart::VI      # range g is gstart[g]:gstop[g]
    gstop::VI
    kptr::VI        # the r-th long segment has the ranges kptr[r]:(kptr[r + 1] - 1)
    partial::VT     # the sum of each range
end
function SegPlan(ptr::Vector{Int})
    short, long, gstart, gstop, kptr = Int[], Int[], Int[], Int[], Int[1]
    for s in 1:(length(ptr) - 1)
        a, b = ptr[s], ptr[s + 1] - 1
        if b - a + 1 <= SHORTROW
            push!(short, s)
        else
            push!(long, s)
            for (start, stop) in _group_ranges(a, b)
                push!(gstart, start)
                push!(gstop, stop)
            end
            push!(kptr, length(gstart) + 1)
        end
    end
    return SegPlan(ptr, short, long, gstart, gstop, kptr, nothing)
end

"""
    place(conv, alloc, plan)

`plan` with its index vectors moved by `conv` and its partial sums allocated by `alloc(n)`.
"""
place(conv, alloc, p::SegPlan) = SegPlan(
    conv(p.ptr), conv(p.short), conv(p.long), conv(p.gstart), conv(p.gstop), conv(p.kptr),
    alloc(length(p.gstart)),
)

# The gradient is gathered from one slot per term and variable, by variable and, within a
# variable, by slot. `(variable, slot)` pairs have no ties in this order, so any sorting
# algorithm gives the same list.
_slot_lt(a, b) = a[1] < b[1] || (a[1] == b[1] && a[2] < b[2])

"""
    ObjPlan(objs)

Where each objective block writes its partial sums: block `k` has one per `GROUPSIZE` of
its terms, after the first `poff[k]`. The objective is the sum of all `n` partial sums.
"""
struct ObjPlan{O, VT}
    poff::O
    n::Int
    partial::VT     # `nothing` on the host
    out::VT         # the sum, one element
end
_npartials(nterms::Int) = cld(nterms, GROUPSIZE)
function ObjPlan(objs)
    n = 0
    off(o) = (k = n; n += _npartials(length(o.itr)); k)
    poff = objs isa _LongTuple ? Int[off(o) for o in Any[objs...]] : map(off, objs)
    return ObjPlan(poff, n, nothing, nothing)
end
place(alloc, p::ObjPlan) = ObjPlan(p.poff, p.n, alloc(p.n), alloc(min(p.n, 1)))

"""
    RowBlock

How one constraint block's terms are evaluated and summed by row. The terms of a short row
are evaluated one per work item, each into its own partial sum; a long row is cut into
ranges, one partial sum each. The partial sums of all blocks are then added per row
(`RowPlan`).
"""
struct RowBlock{VI}
    perm::VI        # the block's terms in row order; a row keeps its terms in order
    nshort::Int     # perm[1:nshort] are the terms of short rows
    gstart::VI      # range g is the terms perm[gstart[g]:gstop[g]]
    gstop::VI
    poff::Int       # the block's partial sums come after the first `poff`
end

"""
    RowPlan(blocks, rows_of_partials, reset)

The constraint rows that several terms add to: `blocks` has a `RowBlock` per block
summed this way and `nothing` for the others, and the partial sums of row `rows[r]` are
`perm[ptr[r]:(ptr[r + 1] - 1)]`.
"""
struct RowPlan{B, VI, VT}
    blocks::B
    n::Int          # partial sums of all blocks
    perm::VI
    ptr::VI
    rows::VI
    reset::VI       # rows of plain constraint blocks that are summed here, cleared first
    partial::VT     # `nothing` on the host
end
function RowPlan(blocks, partial_rows::Vector{Int}, reset::Vector{Int})
    perm, rows, ptr = segment_by_dst(partial_rows)
    return RowPlan(blocks, length(partial_rows), perm, ptr, rows, reset, nothing)
end
place(conv, ::Nothing) = nothing
place(conv, b::RowBlock) = RowBlock(conv(b.perm), b.nshort, conv(b.gstart), conv(b.gstop), b.poff)
function place(conv, alloc, p::RowPlan)
    put(b) = place(conv, b)
    blocks = p.blocks isa Vector ? Any[put(b) for b in p.blocks] : map(put, p.blocks)
    return RowPlan(blocks, p.n, conv(p.perm), conv(p.ptr), conv(p.rows), conv(p.reset), alloc(p.n))
end

# Blocks whose terms may share a row, and so need a `RowBlock`: augmentations, and blocks
# whose rows come from the data (`add_con(c, i => expr for ...)`), alone or as a family.
# Every other block has one term per row.
_shares_rows(con) = false
_shares_rows(::ConstraintAugmentation) = true
_shares_rows(::Constraint{F}) where {P <: Pair, F <: SIMDFunction{P}} = true
_shares_rows(::Constraint{F, I}) where {F, I <: MergedRows} = true
_shares_rows(::Constraint{F, I}) where {P <: Pair, F <: SIMDFunction{P}, I <: MergedRows} = true

# the row of every term of `con`, on the host
_term_rows(con) = Int[offset0(con.f, con.itr, i, _constraint_dims(con)) for i in 1:length(con.itr)]
# the rows a constraint block owns (an augmentation owns none)
_own_rows(::ConstraintAugmentation, rows) = Int[]
_own_rows(con::Constraint, rows) = collect((con.offset + 1):(con.offset + total(con.size)))
_own_rows(::Constraint{F, I}, rows) where {F, I <: MergedRows} = unique!(sort(rows))

"""
    row_block!(partial_rows, reset, rows, own)

The `RowBlock` of a block whose term `t` adds to row `rows[t]`. Appends the row of
each of its partial sums to `partial_rows`, and `own`, the rows that belong to the block, to
`reset`. A block with exactly one term for each of its own rows needs no sum: its
`RowBlock` is empty and nothing is appended.
"""
function row_block!(partial_rows::Vector{Int}, reset::Vector{Int}, rows::Vector{Int}, own::Vector{Int})
    poff = length(partial_rows)
    if !isempty(own)
        sort(rows) == own && return RowBlock(Int[], 0, Int[], Int[], poff)
        Base.append!(reset, own)
    end
    sorted, dstu, ptr = segment_by_dst(rows)
    short, long = Int[], Int[]
    long_segments = Int[]
    for s in eachindex(dstu)
        terms = view(sorted, ptr[s]:(ptr[s + 1] - 1))
        if length(terms) <= SHORTROW
            Base.append!(short, terms)
        else
            push!(long_segments, s)
            Base.append!(long, terms)
        end
    end
    for t in short
        push!(partial_rows, rows[t])
    end
    nshort = length(short)
    gstart, gstop = Int[], Int[]
    a = nshort + 1
    for s in long_segments
        b = a + ptr[s + 1] - ptr[s] - 1
        for (start, stop) in _group_ranges(a, b)
            push!(gstart, start)
            push!(gstop, stop)
            push!(partial_rows, dstu[s])
        end
        a = b + 1
    end
    return RowBlock(Base.append!(short, long), nshort, gstart, gstop, poff)
end

"""
    RowPlan(cons, term_rows = _term_rows)

The plan of a model's constraint blocks. `term_rows(con)` gives the row of every term of a
block on the host; a device model passes a function that reads its blocks there.
"""
function RowPlan(cons::Tuple, term_rows::F = _term_rows) where {F}
    partial_rows, reset = Int[], Int[]
    function block(con)
        _shares_rows(con) || return nothing
        rows = term_rows(con)
        return row_block!(partial_rows, reset, rows, _own_rows(con, rows))
    end
    blocks = cons isa _LongTuple ? Any[block(con) for con in Any[cons...]] : map(block, cons)
    return RowPlan(blocks, partial_rows, reset)
end

# ---- What one work item does ----------------------------------------------------
#
# The bodies of the kernels that follow the plans. A launch layer wraps each in its own
# kernel: a `@kernel` in the KernelAbstractions extension, a plain function in
# ExaModelsCompiler's device tier. The wrapper reads the indices and passes them in: `I`,
# the work item in the launch; `g`, its workgroup; `l`, its position in the workgroup.

# A body that sums over a workgroup also takes `mem`, an array of GROUPSIZE entries shared by
# the workgroup, and `sync`, a function that is a barrier for it: the launch layer has them.

"""
    _group_sum(v, l, mem, sync)

The sum of `v` over the `GROUPSIZE` work items of a workgroup; `l` is this work item. Every
work item of the group has to call it. The upper half of the values is added to the lower
half until one is left, so the order of the sum is fixed, on every backend.
"""
@inline function _group_sum(v, l, mem, sync)
    @inbounds mem[l] = v
    sync()
    s = GROUPSIZE >> 1
    while s > 0
        if l <= s
            @inbounds mem[l] += mem[l + s]
        end
        sync()
        s >>= 1
    end
    return @inbounds mem[1]
end

# A segmented sum is given by an operation: `_segterm(op, t, args)` is term `t`, and
# `_segput!(op, y, s, ptr, acc, args)` stores the sum `acc` of segment `s`.
#
# In a sorted coordinate list, entries are `(key, index)` for a gather and `((i, j), index)`
# for a sparse product, with `args = (coord, V, x)`.
struct _Gather end                          # y[key] += V[index]
@inline _segterm(::_Gather, t, (coord, V, x)) = @inbounds V[coord[t][2]]
@inline _segput!(::_Gather, y, s, ptr, acc, (coord, V, x)) = @inbounds y[coord[ptr[s]][1]] += acc
struct _GatherIndex end                     # y[s] += V[index], as in coalescing duplicates
@inline _segterm(::_GatherIndex, t, (coord, V, x)) = @inbounds V[coord[t][2]]
@inline _segput!(::_GatherIndex, y, s, ptr, acc, args) = @inbounds y[s] += acc
struct _RowSpmv end                         # y[i] += V * x[j]
@inline _segterm(::_RowSpmv, t, (coord, V, x)) = @inbounds V[coord[t][2]] * x[coord[t][1][2]]
@inline _segput!(::_RowSpmv, y, s, ptr, acc, (coord, V, x)) = @inbounds y[coord[ptr[s]][1][1]] += acc
struct _ColSpmv end                         # y[j] += V * x[i]
@inline _segterm(::_ColSpmv, t, (coord, V, x)) = @inbounds V[coord[t][2]] * x[coord[t][1][1]]
@inline _segput!(::_ColSpmv, y, s, ptr, acc, (coord, V, x)) = @inbounds y[coord[ptr[s]][1][2]] += acc
struct _ColSySpmv end                       # y[j] += V * x[i], off-diagonal entries only
@inline function _segterm(::_ColSySpmv, t, (coord, V, x))
    @inbounds c = coord[t]
    return @inbounds c[1][1] != c[1][2] ? V[c[2]] * x[c[1][1]] : zero(eltype(V))
end
@inline _segput!(::_ColSySpmv, y, s, ptr, acc, (coord, V, x)) = @inbounds y[coord[ptr[s]][1][2]] += acc

# short segments: one work item each
@inline function _seg_short!(y, op, ptr, short, args, I)
    @inbounds s = short[I]
    acc = zero(eltype(y))
    @inbounds for t in ptr[s]:(ptr[s + 1] - 1)
        acc += _segterm(op, t, args)
    end
    _segput!(op, y, s, ptr, acc, args)
    return nothing
end
# long segments: one workgroup per range, then one work item per segment
@inline function _seg_range!(partial, op, gstart, gstop, args, g, l, mem, sync)
    acc = zero(eltype(partial))
    @inbounds for t in (gstart[g] + l - 1):GROUPSIZE:gstop[g]
        acc += _segterm(op, t, args)
    end
    res = _group_sum(acc, l, mem, sync)
    l == 1 && (@inbounds partial[g] = res)
    return nothing
end
@inline function _seg_finish!(y, op, ptr, long, kptr, partial, args, I)
    acc = zero(eltype(y))
    @inbounds for k in kptr[I]:(kptr[I + 1] - 1)
        acc += partial[k]
    end
    @inbounds _segput!(op, y, long[I], ptr, acc, args)
    return nothing
end

# the objective: one workgroup per GROUPSIZE terms, then one workgroup over all partial sums
@inline function _obj_range!(partial, f, itr, x, θ, n, poff, I, g, l, mem, sync)
    v = zero(eltype(partial))
    I <= n && (@inbounds v = f(itr[I], x, θ))
    res = _group_sum(v, l, mem, sync)
    l == 1 && (@inbounds partial[poff + g] = res)
    return nothing
end
@inline function _obj_finish!(out, partial, n, l, mem, sync)
    acc = zero(eltype(partial))
    @inbounds for k in l:GROUPSIZE:n
        acc += partial[k]
    end
    res = _group_sum(acc, l, mem, sync)
    l == 1 && (@inbounds out[1] = res)
    return nothing
end

# constraint rows with one term each
@inline function _con_row!(y, f, itr, x, θ, dims, I)
    @inbounds y[offset0(f, itr, I, dims)] = f(itr[I], x, θ)
    return nothing
end
# rows with several terms. `_rowterm(op, f, el, args)` is the term of element `el`:
struct _RowValue end                        # its value
@inline _rowterm(::_RowValue, f, el, (x, θ)) = f(el, x, θ)
@inline function _row_short!(partial, op, f, itr, perm, args, poff, I)
    @inbounds partial[poff + I] = _rowterm(op, f, itr[perm[I]], args)
    return nothing
end
@inline function _row_range!(partial, op, f, itr, perm, gstart, gstop, args, poff, g, l, mem, sync)
    acc = zero(eltype(partial))
    @inbounds for t in (gstart[g] + l - 1):GROUPSIZE:gstop[g]
        acc += _rowterm(op, f, itr[perm[t]], args)
    end
    res = _group_sum(acc, l, mem, sync)
    l == 1 && (@inbounds partial[poff + g] = res)
    return nothing
end
@inline function _row_reset!(y, rows, I)
    @inbounds y[rows[I]] = zero(eltype(y))
    return nothing
end
@inline function _row_finish!(y, partial, perm, ptr, rows, I)
    acc = zero(eltype(y))
    @inbounds for k in ptr[I]:(ptr[I + 1] - 1)
        acc += partial[perm[k]]
    end
    @inbounds y[rows[I]] += acc
    return nothing
end
