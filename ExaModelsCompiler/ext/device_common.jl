# Shared by the device extensions (ExaModelsCompilerCUDAExt, ExaModelsCompilerAMDGPUExt):
# the kernels and the library source of the device tier.  The including module defines
# the backend:
#   - `LP{T}`, `DEVICE` (the `device` symbol), `DEVICE_NAME`, `WITNESS` (the cnlp
#     `P_device` code);
#   - the intrinsics `_tid()` (global thread index, 1-based), `_bid()` / `_lid()` (block
#     and in-block thread index), `_w(p, n)` (a device vector at a pointer),
#     `_shared_f64()` / `_shared_i32()` (block-shared arrays of `RANK1_SPAN` elements) and
#     `_sync()` (block barrier);
#   - `kernel_images()`, returning `(; what, compile)`: a description of the target for the
#     generated comment, and `compile(f, argtypes) -> (entry, state_bytes, image)`, where
#     `image` (a String of text, or a Vector{UInt8}) is what the backend's MiniAOT driver
#     layer loads.

# ── device code ─────────────────────────────────────────────────────────────────
@inline _it(r::UnitRange{Int}) = r
@inline _it(t::Tuple{LP{T}, Int}) where {T} = _w(t[1], t[2])

# A merged block (ExaModels merges every block of a fixed core into families) keeps its
# nonzero offsets and compressors in each row element, not in the SIMDFunction: read them
# from the element, as ExaModels' own KernelAbstractions kernels (kerg_m, kerj_m, kerh_m) do.
@inline _o1(F, el, I) = EM.offset1(F, I)
@inline _o1(F, el::EM.MergedRow, I) = getfield(el, :o1)
@inline _o2(F, el, I) = EM.offset2(F, I)
@inline _o2(F, el::EM.MergedRow, I) = getfield(el, :o2)

# ── sums (device code) ──────────────────────────────────────────────────────────
# The objective, the gradient and the constraint rows with several terms are summed by the
# plans and the bodies of ExaModels' src/reductions.jl, which ExaModels' own GPU kernels wrap
# too, so both give the same bits. An index vector arrives as a pointer and a length.
const TREE = EM.GROUPSIZE           # MiniAOT.launch's block size

# objective: the terms of block b of the launch into partial[poff + b]
function k_objrange(F, it, L::Int, poff::Int, pp::LP{Float64}, pn::Int, xp::LP{Float64}, xn::Int, tp::LP{Float64}, tn::Int)
    EM._obj_range!(_w(pp, pn), F, _it(it), _w(xp, xn), _w(tp, tn), L, poff, _tid(), _bid(), _lid(), _shared_f64(), _sync)
    return
end
# then one workgroup over all partial sums
function k_objfinish(op::LP{Float64}, on::Int, pp::LP{Float64}, pn::Int)
    EM._obj_finish!(_w(op, on), _w(pp, pn), pn, _lid(), _shared_f64(), _sync)
    return
end
# a segmented sum of the gradient's slots, `coord` holding (variable, slot) by variable
function k_segshort(
        yp::LP{Float64}, yn::Int, ptr::LP{Int}, np::Int, sp::LP{Int}, ns::Int,
        cp::LP{Tuple{Int, Int}}, nc::Int, vp::LP{Float64}, vn::Int
    )
    I = _tid()
    I <= ns && EM._seg_short!(_w(yp, yn), EM._Gather(), _w(ptr, np), _w(sp, ns), (_w(cp, nc), _w(vp, vn), nothing), I)
    return
end
function k_segrange(
        pp::LP{Float64}, pn::Int, ap::LP{Int}, bp::LP{Int},
        cp::LP{Tuple{Int, Int}}, nc::Int, vp::LP{Float64}, vn::Int
    )
    EM._seg_range!(
        _w(pp, pn), EM._Gather(), _w(ap, pn), _w(bp, pn), (_w(cp, nc), _w(vp, vn), nothing),
        _bid(), _lid(), _shared_f64(), _sync,
    )
    return
end
function k_segfinish(
        yp::LP{Float64}, yn::Int, ptr::LP{Int}, np::Int, lp::LP{Int}, nl::Int, kp::LP{Int}, pp::LP{Float64}, pn::Int,
        cp::LP{Tuple{Int, Int}}, nc::Int, vp::LP{Float64}, vn::Int
    )
    I = _tid()
    I <= nl && EM._seg_finish!(
        _w(yp, yn), EM._Gather(), _w(ptr, np), _w(lp, nl), _w(kp, nl + 1), _w(pp, pn), (_w(cp, nc), _w(vp, vn), nothing), I,
    )
    return
end
# a constraint block with one term per row
function k_con(F, it, D, L::Int, cp::LP{Float64}, cn::Int, xp::LP{Float64}, xn::Int, tp::LP{Float64}, tn::Int)
    I = _tid()
    I <= L && EM._con_row!(_w(cp, cn), F, _it(it), _w(xp, xn), _w(tp, tn), D, I)
    return
end
# a block with several terms per row: the terms of its short rows, the ranges of its long ones
function k_rowshort(
        F, it, n::Int, poff::Int, mp::LP{Int}, mn::Int, pp::LP{Float64}, pn::Int,
        xp::LP{Float64}, xn::Int, tp::LP{Float64}, tn::Int
    )
    I = _tid()
    I <= n && EM._row_short!(_w(pp, pn), EM._RowValue(), F, _it(it), _w(mp, mn), (_w(xp, xn), _w(tp, tn)), poff, I)
    return
end
function k_rowrange(
        F, it, poff::Int, mp::LP{Int}, mn::Int, ap::LP{Int}, bp::LP{Int}, ng::Int, pp::LP{Float64}, pn::Int,
        xp::LP{Float64}, xn::Int, tp::LP{Float64}, tn::Int
    )
    EM._row_range!(
        _w(pp, pn), EM._RowValue(), F, _it(it), _w(mp, mn), _w(ap, ng), _w(bp, ng), (_w(xp, xn), _w(tp, tn)), poff,
        _bid(), _lid(), _shared_f64(), _sync,
    )
    return
end
# then the partial sums of all blocks by row
function k_rowfinish(cp::LP{Float64}, cn::Int, pp::LP{Float64}, pn::Int, mp::LP{Int}, ptr::LP{Int}, rp::LP{Int}, nr::Int)
    I = _tid()
    I <= nr && EM._row_finish!(_w(cp, cn), _w(pp, pn), _w(mp, pn), _w(ptr, nr + 1), _w(rp, nr), I)
    return
end
function k_grad(F, it, L::Int, bp::LP{Float64}, bn::Int, xp::LP{Float64}, xn::Int, tp::LP{Float64}, tn::Int)
    I = _tid()
    if I <= L
        itr = _it(it); x = _w(xp, xn); θ = _w(tp, tn); buf = _w(bp, bn)
        @inbounds el = itr[I]
        @inbounds EM.grpass(F(el, EM.AdjointNodeSource(x), θ), EM._comp1(F, el), buf, _o1(F, el, I), 0, 1.0)
    end
    return
end
function k_hessobj(F, it, L::Int, hp::LP{Float64}, hn::Int, xp::LP{Float64}, xn::Int, tp::LP{Float64}, tn::Int, w::Float64)
    I = _tid()
    if I <= L
        itr = _it(it); x = _w(xp, xn); θ = _w(tp, tn); hv = _w(hp, hn)
        @inbounds el = itr[I]
        @inbounds EM.hrpass0(
            F(el, EM.SecondAdjointNodeSource(x), θ), EM._comp2(F, el), hv, nothing,
            _o2(F, el, I), 0, w, 0.0
        )
    end
    return
end
function k_jac(F, it, D, L::Int, jp::LP{Float64}, jn::Int, xp::LP{Float64}, xn::Int, tp::LP{Float64}, tn::Int)
    I = _tid()
    if I <= L
        itr = _it(it); x = _w(xp, xn); θ = _w(tp, tn); jv = _w(jp, jn)
        @inbounds el = itr[I]
        @inbounds EM.jrpass(
            F(el, EM.AdjointNodeSource(x), θ), EM._comp1(F, el), EM.offset0(F, itr, I, D),
            jv, nothing, _o1(F, el, I), 0, 1.0
        )
    end
    return
end
function k_hesscon(
        F, it, D, L::Int, hp::LP{Float64}, hn::Int, xp::LP{Float64}, xn::Int, tp::LP{Float64}, tn::Int,
        yp::LP{Float64}, yn::Int
    )
    I = _tid()
    if I <= L
        itr = _it(it); x = _w(xp, xn); θ = _w(tp, tn); hv = _w(hp, hn); y = _w(yp, yn)
        @inbounds el = itr[I]
        @inbounds EM.hrpass0(
            F(el, EM.SecondAdjointNodeSource(x), θ), EM._comp2(F, el), hv, nothing,
            _o2(F, el, I), 0, y[EM.offset0(F, itr, I, D)], 0.0
        )
    end
    return
end

# ── buffered subexpressions (device code) ───────────────────────────────────────
# The pipeline is ExaModels' KernelAbstractions one (ext/ExaModelsKABuffered.jl), driven by
# the programs of `ExaModels.subexpr_programs`: stage kernels evaluate the subexpressions
# into θ and their one-level derivatives, the block kernels write extended buffers, and
# index programs (`MiniAOT.Seg`) map those onto the model's own derivatives.

# y[dstu[s]] += Σ term(l) over segment s; term is A[a] (mode 0), A[a] B[b] (1) or c A[a] B[b] (2)
function k_seg(
        yp::LP{Float64}, yn::Int, dp::LP{Int}, pp::LP{Int}, ns::Int, ap::LP{Int}, bp::LP{Int},
        cp::LP{Float64}, ne::Int, Ap::LP{Float64}, An::Int, Bp::LP{Float64}, Bn::Int, mode::Int
    )
    s = _tid()
    if s <= ns
        y = _w(yp, yn); d = _w(dp, ns); ptr = _w(pp, ns + 1); a = _w(ap, ne); A = _w(Ap, An)
        acc = 0.0
        @inbounds if mode == 0
            for l in ptr[s]:(ptr[s + 1] - 1)
                acc += A[a[l]]
            end
        elseif mode == 1
            b = _w(bp, ne); B = _w(Bp, Bn)
            for l in ptr[s]:(ptr[s + 1] - 1)
                acc += A[a[l]] * B[b[l]]
            end
        else
            b = _w(bp, ne); c = _w(cp, ne); B = _w(Bp, Bn)
            for l in ptr[s]:(ptr[s + 1] - 1)
                acc += c[l] * A[a[l]] * B[b[l]]
            end
        end
        @inbounds y[d[s]] += acc
    end
    return
end
# μ ∇v ∇vᵀ of the sum slots, by Hessian row (`krank1_gather` / `krank1_chunk` /
# `krank1_sum` in ExaModelsKABuffered, same constants): pass 1 writes one partial row per
# chunk of a row's slot entries, one 256-thread block per chunk (MiniAOT.launch's block
# size); pass 2 sums the partial rows into each destination.
const RANK1_GROUP = 256
const RANK1_SPAN = 1024
function k_rank1_gather(rvp::LP{Float64}, nrv::Int, resp::LP{Float64}, nres::Int, rrp::LP{Int})
    i = _tid()
    if i <= nrv
        rv = _w(rvp, nrv); res = _w(resp, nres); rk_res = _w(rrp, nrv)
        @inbounds rv[i] = res[rk_res[i]]
    end
    return
end
function k_rank1_chunk(
        scp::LP{Float64}, nsc::Int, crp::LP{Int}, clp::LP{Int}, chp::LP{Int}, cop::LP{Int}, nch::Int,
        imp::LP{Int}, ibp::LP{Int}, iap::LP{Int}, ninc::Int, rcp::LP{Int}, rvp::LP{Float64}, nrv::Int,
        qpp::LP{Int}, qcp::LP{Int}, nrow::Int, nq::Int, mup::LP{Float64}, nmu::Int
    )
    g = _bid()
    l = _lid()
    G = RANK1_GROUP
    sc = _shared_f64()
    pos = _shared_i32()
    scratch = _w(scp, nsc); ch_row = _w(crp, nch); ch_lo = _w(clp, nch); ch_hi = _w(chp, nch); ch_off = _w(cop, nch)
    inc_mu = _w(imp, ninc); inc_base = _w(ibp, ninc); inc_a = _w(iap, ninc); rk_col = _w(rcp, nrv); rv = _w(rvp, nrv)
    rr_ptr = _w(qpp, nrow + 1); rr_col = _w(qcp, nq); μs = _w(mup, nmu)
    @inbounds begin
        r = ch_row[g]
        lo = rr_ptr[r]
        hi = rr_ptr[r + 1] - 1
        off = ch_off[g] + 1 - lo
        c0 = rr_col[lo]
        loc = r - c0 < RANK1_SPAN
        p = lo + l - 1
        while p <= hi
            if loc
                sc[p - lo + 1] = 0.0
                pos[rr_col[p] - c0 + 1] = (p - lo + 1) % Int32   # < RANK1_SPAN: no InexactError path
            else
                scratch[off + p] = 0.0
            end
            p += G
        end
        _sync()
        for t in ch_lo[g]:ch_hi[g]
            μ = μs[inc_mu[t]]
            if !iszero(μ)
                base = inc_base[t]
                a = inc_a[t]
                va = μ * rv[base + a]
                b = l
                while b <= a
                    c = rk_col[base + b]
                    v = va * rv[base + b]
                    if loc
                        sc[pos[c - c0 + 1]] += v
                    else
                        scratch[off + EM.rank1_seek(rr_col, lo, hi, c)] += v
                    end
                    b += G
                end
            end
            _sync()
        end
        if loc
            p = lo + l - 1
            while p <= hi
                scratch[off + p] = sc[p - lo + 1]
                p += G
            end
        end
    end
    return
end
function k_rank1_sum(
        yp::LP{Float64}, yn::Int, rwp::LP{Int}, qpp::LP{Int}, qdp::LP{Int}, nq::Int, nrow::Int,
        rcp::LP{Int}, cop::LP{Int}, nch::Int, scp::LP{Float64}, nsc::Int
    )
    e = _tid()
    if e <= nq
        y = _w(yp, yn); rr_row = _w(rwp, nq); rr_ptr = _w(qpp, nrow + 1); rr_dst = _w(qdp, nq)
        rch_ptr = _w(rcp, nrow + 1); ch_off = _w(cop, nch); scratch = _w(scp, nsc)
        @inbounds begin
            r = rr_row[e]
            j = e - rr_ptr[r] + 1
            acc = 0.0
            for c in rch_ptr[r]:(rch_ptr[r + 1] - 1)
                acc += scratch[ch_off[c] + j]
            end
            y[rr_dst[e]] += acc
        end
    end
    return
end
# a sum stage: θ[off + s] = init[s] + Σ w[m] source(m)
function k_sumstage(
        tp::LP{Float64}, tn::Int, pp::LP{Int}, ns::Int, sp::LP{Int}, wp::LP{Float64}, ne::Int,
        ip::LP{Float64}, xp::LP{Float64}, xn::Int, off::Int
    )
    s = _tid()
    if s <= ns
        θ = _w(tp, tn); ptr = _w(pp, ns + 1); src = _w(sp, ne); w = _w(wp, ne); init = _w(ip, ns); x = _w(xp, xn)
        acc = 0.0
        @inbounds for m in ptr[s]:(ptr[s + 1] - 1)
            acc += src[m] > 0 ? w[m] * x[src[m]] : w[m] * θ[-src[m]]
        end
        @inbounds θ[off + s] = init[s] + acc
    end
    return
end
# a stage of tree subexpressions: values, one-level Jacobian, Hessian replay
function k_sync(F, it, L::Int, tp::LP{Float64}, tn::Int, xp::LP{Float64}, xn::Int, off::Int)
    I = _tid()
    if I <= L
        itr = _it(it); x = _w(xp, xn); θ = _w(tp, tn)
        @inbounds θ[off + I] = F(itr[I], x, θ)
    end
    return
end
function k_stagej(F, it, L::Int, yp::LP{Float64}, yn::Int, xp::LP{Float64}, xn::Int, tp::LP{Float64}, tn::Int, o1base::Int)
    I = _tid()
    if I <= L
        itr = _it(it); x = _w(xp, xn); θ = _w(tp, tn); y = _w(yp, yn)
        @inbounds EM.jrpass(
            F(itr[I], EM.AdjointNodeSource(x), θ), F.comp1, 0, y, nothing,
            o1base + (I - 1) * F.o1step, 0, 1.0
        )
    end
    return
end
function k_stageh(
        F, it, L::Int, hp::LP{Float64}, hn::Int, xp::LP{Float64}, xn::Int, tp::LP{Float64}, tn::Int,
        lp::LP{Float64}, mp::LP{Float64}, nθ::Int, θoff::Int, o2base::Int
    )
    I = _tid()
    if I <= L
        itr = _it(it); x = _w(xp, xn); θ = _w(tp, tn); hv = _w(hp, hn); λ = _w(lp, nθ); μ = _w(mp, nθ)
        @inbounds EM.hrpass(
            F(itr[I], EM.SecondAdjointNodeSource(x), θ), F.comp2, hv, nothing,
            o2base + (I - 1) * F.o2step, 0, λ[θoff + I], μ[θoff + I]
        )
    end
    return
end
# λ seeds: objective gradient weighted by σ, constraint Jacobian rows weighted by y
function k_gradw(F, it, L::Int, bp::LP{Float64}, bn::Int, xp::LP{Float64}, xn::Int, tp::LP{Float64}, tn::Int, w::Float64)
    I = _tid()
    if I <= L
        itr = _it(it); x = _w(xp, xn); θ = _w(tp, tn); buf = _w(bp, bn)
        @inbounds el = itr[I]
        @inbounds EM.grpass(F(el, EM.AdjointNodeSource(x), θ), EM._comp1(F, el), buf, _o1(F, el, I), 0, w)
    end
    return
end
function k_jacw(
        F, it, D, L::Int, jp::LP{Float64}, jn::Int, xp::LP{Float64}, xn::Int, tp::LP{Float64}, tn::Int,
        yp::LP{Float64}, yn::Int
    )
    I = _tid()
    if I <= L
        itr = _it(it); x = _w(xp, xn); θ = _w(tp, tn); jv = _w(jp, jn); y = _w(yp, yn)
        @inbounds el = itr[I]
        @inbounds r = EM.offset0(F, itr, I, D)
        @inbounds EM.jrpass(
            F(el, EM.AdjointNodeSource(x), θ), EM._comp1(F, el), r, jv, nothing, _o1(F, el, I), 0, y[r]
        )
    end
    return
end

# ── library source for one model ────────────────────────────────────────────────
_isrange(itr) = itr isa UnitRange{Int}
_itrtype(itr) = _isrange(itr) ? UnitRange{Int} : Tuple{LP{eltype(collect(itr))}, Int}

# A model with oracles: the oracle callbacks are host Julia functions, which have no
# device form here. Its device callbacks evaluate on the host: they copy x (and y) from
# the device, call the host callbacks the library already carries, and copy the result
# back. The ABI is that of every other device tier, and the values are the host tier's.
function _host_fallback_source(p::AbstractString)
    io = IOBuffer()
    pr(s...) = println(io, s...)
    pr("    # ── device tier for `$p`: host fallback (the model has oracles) ──")
    pr("    Base.@ccallable function $(p)_device(id::Int64)::Int64")
    pr("        return _valid_$p(id) ? Int64($WITNESS) : Int64(-1)")
    pr("    end")
    cb(name, sig, body) = begin
        pr("    Base.@ccallable function $(p)_$name($sig)::Int64")
        pr("        _valid_$p(id) || return Int64(1)")
        pr("        try")
        pr("            m = MODELS_$p[Int(id)]; n = m.meta.nvar; x = MiniAOT.dtoh(xh, n)")
        print(io, body)
        pr("            return Int64(0)")
        pr("        catch")
        pr("            return Int64(2)")
        pr("        end")
        pr("    end")
    end
    cb(
        "obj_d", "id::Int64, xh::Ptr{Cdouble}, out::Ptr{Cdouble}",
        "            unsafe_store!(out, ExaModels.obj(m, x))\n"
    )
    cb(
        "grad_d", "id::Int64, xh::Ptr{Cdouble}, gh::Ptr{Cdouble}",
        "            MiniAOT.htod!(gh, ExaModels.grad!(m, x, zeros(n)))\n"
    )
    cb(
        "cons_d", "id::Int64, xh::Ptr{Cdouble}, ch::Ptr{Cdouble}",
        "            k = m.meta.ncon; k == 0 || MiniAOT.htod!(ch, ExaModels.cons_nln!(m, x, zeros(k)))\n"
    )
    cb(
        "jac_d", "id::Int64, xh::Ptr{Cdouble}, vh::Ptr{Cdouble}",
        "            z = m.meta.nnzj; z == 0 || MiniAOT.htod!(vh, ExaModels.jac_coord!(m, x, zeros(z)))\n"
    )
    cb(
        "hess_d", "id::Int64, xh::Ptr{Cdouble}, yh::Ptr{Cdouble}, obj_weight::Cdouble, vh::Ptr{Cdouble}",
        "            z = m.meta.nnzh; y = MiniAOT.dtoh(yh, m.meta.ncon)\n" *
            "            z == 0 || MiniAOT.htod!(vh, ExaModels.hess_coord!(m, x, y, zeros(z); obj_weight = obj_weight))\n"
    )
    return String(take!(io))
end

function _device_source_common(p::AbstractString, probe)
    probe isa EM.ExaModelWithOracle && return _host_fallback_source(p)
    objs, cons = probe.objs, probe.cons
    (objs isa Tuple && cons isa Tuple) || error(
        "`$p`: device = :$DEVICE needs the model's blocks stored as a Tuple; this model " *
            "has too many blocks for that ($(length(objs)) objective, $(length(cons)) constraint)"
    )
    stages = probe.subexprs
    buffered = stages !== ()
    stages isa Tuple || error("`$p`: device = :$DEVICE needs the model's buffered stages stored as a Tuple")
    V = (LP{Float64}, Int)                          # a vector argument: pointer, length
    VI = (LP{Int}, Int)
    VC = (LP{Tuple{Int, Int}}, Int)
    shared = [k for (k, b) in enumerate(cons) if EM._shares_rows(b)]     # blocks with several terms per row
    kernels = Tuple{String, Any, Tuple}[]
    for (k, b) in enumerate(objs)
        F = typeof(b.f); IT = _itrtype(b.itr)
        push!(kernels, ("objrange_$k", k_objrange, (F, IT, Int, Int, V..., V..., V...)))
        push!(kernels, ("grad_$k", k_grad, (F, IT, Int, V..., V..., V...)))
        push!(kernels, ("hessobj_$k", k_hessobj, (F, IT, Int, V..., V..., V..., Float64)))
    end
    for (k, b) in enumerate(cons)
        F = typeof(b.f); IT = _itrtype(b.itr); D = typeof(EM._constraint_dims(b))
        b isa EM.Constraint && push!(kernels, ("con_$k", k_con, (F, IT, D, Int, V..., V..., V...)))
        if EM._shares_rows(b)
            push!(kernels, ("rowshort_$k", k_rowshort, (F, IT, Int, Int, VI..., V..., V..., V...)))
            push!(kernels, ("rowrange_$k", k_rowrange, (F, IT, Int, VI..., LP{Int}, LP{Int}, Int, V..., V..., V...)))
        end
        push!(kernels, ("jac_$k", k_jac, (F, IT, D, Int, V..., V..., V...)))
        push!(kernels, ("hesscon_$k", k_hesscon, (F, IT, D, Int, V..., V..., V..., V...)))
    end
    push!(kernels, ("objfinish", k_objfinish, (V..., V...)))
    isempty(shared) || push!(kernels, ("rowfinish", k_rowfinish, (V..., V..., LP{Int}, LP{Int}, VI...)))
    if !buffered
        push!(kernels, ("segshort", k_segshort, (V..., VI..., VI..., VC..., V...)))
        push!(kernels, ("segrange", k_segrange, (V..., LP{Int}, LP{Int}, VC..., V...)))
        push!(kernels, ("segfinish", k_segfinish, (V..., VI..., VI..., LP{Int}, V..., VC..., V...)))
    else
        push!(kernels, ("seg", k_seg, (V..., LP{Int}, LP{Int}, Int, LP{Int}, LP{Int}, LP{Float64}, Int, V..., V..., Int)))
        push!(kernels, ("rank1_gather", k_rank1_gather, (V..., V..., LP{Int})))
        push!(kernels, ("rank1_chunk", k_rank1_chunk, (V..., LP{Int}, LP{Int}, LP{Int}, LP{Int}, Int, LP{Int}, LP{Int}, LP{Int}, Int, LP{Int}, LP{Float64}, Int, LP{Int}, LP{Int}, Int, Int, V...)))
        push!(kernels, ("rank1_sum", k_rank1_sum, (V..., LP{Int}, LP{Int}, LP{Int}, Int, Int, LP{Int}, LP{Int}, Int, V...)))
        any(st -> st isa EM.SubexprSumStage, stages) &&
            push!(kernels, ("sumstage", k_sumstage, (V..., LP{Int}, Int, LP{Int}, LP{Float64}, Int, LP{Float64}, V..., Int)))
        for (k, st) in enumerate(stages)
            st isa EM.SubexprStage || continue
            F = typeof(st.f); IT = _itrtype(st.itr)
            push!(kernels, ("sync_$k", k_sync, (F, IT, Int, V..., V..., Int)))
            push!(kernels, ("stagej_$k", k_stagej, (F, IT, Int, V..., V..., V..., Int)))
            push!(kernels, ("stageh_$k", k_stageh, (F, IT, Int, V..., V..., V..., LP{Float64}, LP{Float64}, Int, Int, Int)))
        end
        for (k, b) in enumerate(objs)
            push!(kernels, ("gradw_$k", k_gradw, (typeof(b.f), _itrtype(b.itr), Int, V..., V..., V..., Float64)))
        end
        for (k, b) in enumerate(cons)
            push!(kernels, ("jacw_$k", k_jacw, (typeof(b.f), _itrtype(b.itr), typeof(EM._constraint_dims(b)), Int, V..., V..., V..., V...)))
        end
    end

    io = IOBuffer()
    pr(s...) = println(io, s...)
    images = kernel_images()
    pr("    # ── device tier for `$p` ($(images.what)) ──")
    pr("    module KERNELS_$p")
    pr("    import ..MiniAOT")
    for (name, f, args) in kernels
        entry, sb, img = images.compile(f, args)
        # text (PTX) as a string literal; binary as hex, which survives the source round trip
        lit = img isa String ? repr(img) : "hex2bytes(\"$(bytes2hex(img))\")"
        pr("    const $name = MiniAOT.Kernel($(repr(entry)), $sb, $lit)")
    end
    pr("    end")
    # Per-instance device state.  Block data types are read off the instance type,
    # so nothing here names a type the generated module cannot see.
    arrblocks = [(kind, k) for (kind, list) in ((:obj, objs), (:con, cons)) for (k, b) in enumerate(list) if !_isrange(b.itr)]
    blk(kind, k) = kind === :obj ? "m.objs[$k]" : "m.cons[$k]"
    pr("    const _MT_$p = eltype(typeof(MODELS_$p))")
    pr("    _itrT_$p(B) = eltype(fieldtype(B, :itr))")
    pr("    mutable struct GPU_$(p)_T")
    pr("        theta::MiniAOT.Buffer{Float64}; gbuf::MiniAOT.Buffer{Float64}")
    # the plans of the sums (ExaModels' src/reductions.jl), placed on the device: `gseg` sums the
    # gradient's slots `gcoord` by variable, `obj` the objective's partial sums, `rows` the
    # partial sums of the constraint rows with several terms, which the blocks' `row_k` write
    pr("        gcoord::MiniAOT.Buffer{Tuple{Int, Int}}; gseg::ExaModels.SegPlan{MiniAOT.Buffer{Int}, MiniAOT.Buffer{Float64}}")
    pr("        obj::ExaModels.ObjPlan{NTuple{$(length(objs)), Int}, MiniAOT.Buffer{Float64}}")
    pr("        rows::ExaModels.RowPlan{Tuple{}, MiniAOT.Buffer{Int}, MiniAOT.Buffer{Float64}}")
    for k in shared
        pr("        row_$k::ExaModels.RowBlock{MiniAOT.Buffer{Int}}")
    end
    for (kind, k) in arrblocks
        pr("        $(kind)_$k::MiniAOT.Buffer{_itrT_$p(fieldtype(fieldtype(_MT_$p, :$(kind)s), $k))}")
    end
    pr("    end")
    pr("    const GPU_$p = GPU_$(p)_T[]")
    pr("    # gradient slots of one objective row: a merged row's count is its compressor's range")
    pr("    _ns_$p(f, el) = f.o1step")
    pr("    _ns_$p(f, el::ExaModels.MergedRow) = foldl(max, getfield(el, :comp1).inner; init = 0)")
    pr("    function _mkgpu_$p(m)")
    # Gradient scatter plan: which variable each per-term buffer slot belongs to,
    # computed on the host with the same pass the KernelAbstractions backend uses.
    # The buffer spans every objective row's slots: its end is the largest row offset
    # plus that row's slot count, read per row so merged blocks (offsets in the rows) and
    # plain ones (o1 + o1step * (i - 1)) are sized alike.
    pr("        nb = 0")
    for (k, b) in enumerate(objs)
        pr("        let b = $(blk(:obj, k)), itr = vec(collect(b.itr))")
        pr("            for i in eachindex(itr)")
        pr("                nb = max(nb, ExaModels.offset1(b, i) + _ns_$p(b.f, itr[i]))")
        pr("            end")
        pr("        end")
    end
    pr("        gs = fill((0, 0), nb)")
    for (k, b) in enumerate(objs)
        pr("        let b = $(blk(:obj, k)), itr = vec(collect(b.itr))")
        pr("            for i in eachindex(itr)")
        pr("                ExaModels.grpass(b.f.f(itr[i], ExaModels.AdjointNodeSource(ExaModels.NaNSource{Float64}()), ExaModels.NaNSource{Float64}()),")
        pr("                                 ExaModels._comp1(b.f, itr[i]), gs, ExaModels.offset1(b, i), 0, NaN)")
        pr("            end")
        pr("        end")
    end
    pr("        # sorted as (variable, slot) pairs: by variable, the slots of a variable in order")
    pr("        coord = sort!(Tuple{Int, Int}[(first(g), last(g)) for g in gs if first(g) != 0])")
    pr("        gptr = Int[1]")
    pr("        for k in 2:length(coord)")
    pr("            first(coord[k]) == first(coord[k - 1]) || push!(gptr, k)")
    pr("        end")
    pr("        isempty(coord) || push!(gptr, length(coord) + 1)")
    pr("        # block by block, as `ExaModels.ObjPlan(objs)` and `ExaModels.RowPlan(cons)` do, but without")
    pr("        # a loop over blocks of different types")
    pr("        np = 0")
    for (k, b) in enumerate(objs)
        pr("        poff_$k = np; np += ExaModels._npartials(length($(blk(:obj, k)).itr))")
    end
    pr("        obj = ExaModels.ObjPlan(($(join(["poff_$k, " for k in eachindex(objs)]))), np, nothing, nothing)")
    pr("        partial_rows, reset = Int[], Int[]")
    for k in shared
        pr("        rows_$k = ExaModels._term_rows($(blk(:con, k)))")
        pr("        row_$k = ExaModels.row_block!(partial_rows, reset, rows_$k, ExaModels._own_rows($(blk(:con, k)), rows_$k))")
    end
    pr("        ints(v) = MiniAOT.Buffer(v)")
    pr("        floats(n) = MiniAOT.Buffer{Float64}(n)")
    pr("        GPU_$(p)_T(MiniAOT.Buffer(Vector{Float64}(m.θ)), MiniAOT.Buffer{Float64}(nb),")
    pr("                  MiniAOT.Buffer(coord), ExaModels.place(ints, floats, ExaModels.SegPlan(gptr)), ExaModels.place(floats, obj),")
    pr(
        "                  ExaModels.place(ints, floats, ExaModels.RowPlan((), partial_rows, reset))",
        join([", ExaModels.place(ints, row_$k)" for k in shared]),
        join([", MiniAOT.Buffer(vec(collect($(blk(kind, k)).itr)))" for (kind, k) in arrblocks]), ")"
    )
    pr("    end")
    pr("    function _gpu_$p(id::Int)")
    pr("        while length(GPU_$p) < id")
    pr("            push!(GPU_$p, _mkgpu_$p(MODELS_$p[length(GPU_$p) + 1]))")
    pr("        end")
    pr("        g = GPU_$p[id]")
    pr("        # parameters are live instance state (P_set_value): refresh before every evaluation")
    pr("        isempty(MODELS_$p[id].θ) || MiniAOT.upload!(g.theta, Vector{Float64}(MODELS_$p[id].θ))")
    pr("        return g")
    pr("    end")
    if buffered
        # programs and buffers of the buffered stages, built on the host once per instance
        pr("    mutable struct BUF_$(p)_T")
        pr("        stage_ext::MiniAOT.Buffer{Float64}; res::MiniAOT.Buffer{Float64}; cons_ext::MiniAOT.Buffer{Float64}")
        pr("        hess_ext::MiniAOT.Buffer{Float64}; C::MiniAOT.Buffer{Float64}; abuf::MiniAOT.Buffer{Float64}")
        pr("        abuf2::MiniAOT.Buffer{Float64}; y_ext::MiniAOT.Buffer{Float64}")
        pr("        grad_scatter::MiniAOT.Seg; lam_obj::MiniAOT.Seg; lam_con::MiniAOT.Seg; mu_cons::MiniAOT.Seg")
        pr("        jac_copy::MiniAOT.Seg; jac_prod::MiniAOT.Seg; hess_copy::MiniAOT.Seg")
        pr("        grad_chain::Vector{MiniAOT.Seg}; lam_chain::Vector{MiniAOT.Seg}; mu_stage::Vector{MiniAOT.Seg}")
        pr("        res_copy::Vector{MiniAOT.Seg}; res_prod::Vector{MiniAOT.Seg}; ccopy::Vector{MiniAOT.Seg}")
        pr("        cmul1::Vector{MiniAOT.Seg}; cmul2::Vector{MiniAOT.Seg}; amul::Vector{MiniAOT.Seg}; hmul::Vector{MiniAOT.Seg}")
        pr("        r1_res::MiniAOT.Buffer{Int}; r1_col::MiniAOT.Buffer{Int}; r1_rv::MiniAOT.Buffer{Float64}")
        pr("        r1_incmu::MiniAOT.Buffer{Int}; r1_incbase::MiniAOT.Buffer{Int}; r1_inca::MiniAOT.Buffer{Int}; r1_rrptr::MiniAOT.Buffer{Int}; r1_rrcol::MiniAOT.Buffer{Int}")
        pr("        r1_rrdst::MiniAOT.Buffer{Int}; r1_rrrow::MiniAOT.Buffer{Int}; r1_chrow::MiniAOT.Buffer{Int}; r1_chlo::MiniAOT.Buffer{Int}")
        pr("        r1_chhi::MiniAOT.Buffer{Int}; r1_choff::MiniAOT.Buffer{Int}; r1_rchptr::MiniAOT.Buffer{Int}; r1_scratch::MiniAOT.Buffer{Float64}")
        pr("        θoff::Vector{Int}; o1base::Vector{Int}; o2base::Vector{Int}; nθ::Int")
        stfields = String[]
        for (k, st) in enumerate(stages)
            if st isa EM.SubexprSumStage
                pr("        st$(k)_ptr::MiniAOT.Buffer{Int}; st$(k)_src::MiniAOT.Buffer{Int}; st$(k)_w::MiniAOT.Buffer{Float64}; st$(k)_init::MiniAOT.Buffer{Float64}")
                push!(
                    stfields, "MiniAOT.Buffer(Vector{Int}(m.subexprs[$k].ptr)), MiniAOT.Buffer(Vector{Int}(m.subexprs[$k].src)), " *
                        "MiniAOT.Buffer(Vector{Float64}(m.subexprs[$k].w)), MiniAOT.Buffer(Vector{Float64}(m.subexprs[$k].init))"
                )
            elseif !_isrange(st.itr)
                pr("        st$(k)_itr::MiniAOT.Buffer{_itrT_$p(fieldtype(fieldtype(_MT_$p, :subexprs), $k))}")
                push!(stfields, "MiniAOT.Buffer(vec(collect(m.subexprs[$k].itr)))")
            end
        end
        pr("    end")
        pr("    const BUF_$p = BUF_$(p)_T[]")
        pr("    function _mkbuf_$p(m, nnzg)")
        pr("        sj = m.sjac; sh = m.shess")
        pr("        nnzj = length(sj.cons_ext)")
        pr("        nnzh = minimum(sh.stage_o2)   # hess_ext holds the consumers' entries first")
        pr("        _, _, localrows = ExaModels._build_subexpr_jac(Float64, m.subexprs, m.cons, nnzj)")
        pr("        P = ExaModels.subexpr_programs(Float64, m.subexprs, m.objs, m.cons, m.meta.nvar, length(m.θ), nnzg, nnzj, nnzh, sj, sh, localrows)")
        pr("        _c(q) = MiniAOT.Seg(q.dst, q.src)")
        pr("        _p(q) = MiniAOT.Seg(q.dst, q.a, q.b)")
        pr("        _pc(q) = MiniAOT.Seg(q.dst, q.a, q.b, Vector{Float64}(q.c))")
        pr("        ch = ExaModels.rank1_chunks(sh)")
        pr("        _B(k) = MiniAOT.Buffer{Float64}(k)")
        pr("        return BUF_$(p)_T(")
        pr("            _B(P.n_stage_ext), _B(P.n_res), _B(P.n_cons_ext), _B(P.n_hess_ext), _B(P.n_C), _B(P.nθ), _B(P.nθ), _B(P.nvar + P.nθ),")
        pr("            _c(P.grad_scatter), _c(P.lam_obj), _c(P.lam_con), _c(P.mu_cons), _c(P.jac_copy), _p(P.jac_prod), _c(P.hess_copy),")
        pr("            MiniAOT.Seg[_p(q) for q in P.grad_chain], MiniAOT.Seg[_p(q) for q in P.lam_chain], MiniAOT.Seg[_c(q) for q in P.mu_stage],")
        pr("            MiniAOT.Seg[_c(q) for q in P.res_copy], MiniAOT.Seg[_p(q) for q in P.res_prod], MiniAOT.Seg[_c(q) for q in P.ccopy],")
        pr("            MiniAOT.Seg[_p(q) for q in P.cmul1], MiniAOT.Seg[_p(q) for q in P.cmul2], MiniAOT.Seg[_pc(q) for q in P.amul], MiniAOT.Seg[_pc(q) for q in P.hmul],")
        pr("            MiniAOT.Buffer(sh.rk_res), MiniAOT.Buffer(sh.rk_col), MiniAOT.Buffer{Float64}(length(sh.rk_res)),")
        pr("            MiniAOT.Buffer(sh.rk_slot[sh.inc_k]), MiniAOT.Buffer(sh.rk_ptr[sh.inc_k] .- 1), MiniAOT.Buffer(sh.inc_a), MiniAOT.Buffer(sh.rr_ptr), MiniAOT.Buffer(sh.rr_col),")
        pr("            MiniAOT.Buffer(sh.rr_dst), MiniAOT.Buffer(ch.rr_row), MiniAOT.Buffer(ch.ch_row), MiniAOT.Buffer(ch.ch_lo),")
        pr("            MiniAOT.Buffer(ch.ch_hi), MiniAOT.Buffer(ch.ch_off), MiniAOT.Buffer(ch.rch_ptr), MiniAOT.Buffer{Float64}(ch.nscratch),")
        pr("            P.θoff, P.o1base, P.o2base, P.nθ", isempty(stfields) ? "" : ",")
        isempty(stfields) || pr("            ", join(stfields, ", "))
        pr("        )")
        pr("    end")
        pr("    function _buf_$p(id::Int)")
        pr("        while length(BUF_$p) < id")
        pr("            k = length(BUF_$p) + 1")
        pr("            push!(BUF_$p, _mkbuf_$p(MODELS_$p[k], length(GPU_$p[k].gbuf)))")
        pr("        end")
        pr("        return BUF_$p[id]")
        pr("    end")
        pr("    # y[dstu[s]] += Σ term over segment s of program q; mode 0: A[a], 1: A[a] B[b], 2: c A[a] B[b]")
        pr("    function _seg_$p(y, yn, q::MiniAOT.Seg, A, An, B, Bn, mode)")
        pr("        q.ns == 0 && return nothing")
        pr("        MiniAOT.launch(KERNELS_$p.seg, q.ns, y, yn, MiniAOT.devptr(q.dstu), MiniAOT.devptr(q.ptr), q.ns,")
        pr("                       MiniAOT.devptr(q.a), MiniAOT.devptr(q.b), MiniAOT.devptr(q.c), q.ne, A, An, B, Bn, mode)")
        pr("    end")
        pr("    function _rank1_$p(y, yn, bf)")
        pr("        nch = length(bf.r1_chrow); nq = length(bf.r1_rrdst); nrow = length(bf.r1_rrptr) - 1")
        pr("        nq == 0 && return nothing")
        pr("        MiniAOT.launch(KERNELS_$p.rank1_gather, length(bf.r1_rv), MiniAOT.devptr(bf.r1_rv), length(bf.r1_rv),")
        pr("                       MiniAOT.devptr(bf.res), length(bf.res), MiniAOT.devptr(bf.r1_res))")
        pr("        MiniAOT.launch(KERNELS_$p.rank1_chunk, nch * $(RANK1_GROUP), MiniAOT.devptr(bf.r1_scratch), length(bf.r1_scratch),")
        pr("                       MiniAOT.devptr(bf.r1_chrow), MiniAOT.devptr(bf.r1_chlo), MiniAOT.devptr(bf.r1_chhi), MiniAOT.devptr(bf.r1_choff), nch,")
        pr("                       MiniAOT.devptr(bf.r1_incmu), MiniAOT.devptr(bf.r1_incbase), MiniAOT.devptr(bf.r1_inca), length(bf.r1_inca),")
        pr("                       MiniAOT.devptr(bf.r1_col), MiniAOT.devptr(bf.r1_rv), length(bf.r1_rv),")
        pr("                       MiniAOT.devptr(bf.r1_rrptr), MiniAOT.devptr(bf.r1_rrcol), nrow, nq,")
        pr("                       MiniAOT.devptr(bf.abuf2), length(bf.abuf2))")
        pr("        MiniAOT.launch(KERNELS_$p.rank1_sum, nq, y, yn, MiniAOT.devptr(bf.r1_rrrow), MiniAOT.devptr(bf.r1_rrptr),")
        pr("                       MiniAOT.devptr(bf.r1_rrdst), nq, nrow, MiniAOT.devptr(bf.r1_rchptr), MiniAOT.devptr(bf.r1_choff), nch,")
        pr("                       MiniAOT.devptr(bf.r1_scratch), length(bf.r1_scratch))")
        pr("    end")
    end
    if !buffered
        pr("    # y[v] += the sum of the slots of variable v, by the plan q")
        pr("    function _gather_$p(y, yn, q, coord, V)")
        pr("        c = MiniAOT.devptr(coord); nc = length(coord); v = MiniAOT.devptr(V); vn = length(V)")
        pr("        ptr = MiniAOT.devptr(q.ptr); np = length(q.ptr); part = MiniAOT.devptr(q.partial); ng = length(q.partial)")
        pr("        MiniAOT.launch(KERNELS_$p.segshort, length(q.short), y, yn, ptr, np, MiniAOT.devptr(q.short), length(q.short), c, nc, v, vn)")
        pr("        MiniAOT.launch(KERNELS_$p.segrange, ng * $(TREE), part, ng, MiniAOT.devptr(q.gstart), MiniAOT.devptr(q.gstop), c, nc, v, vn)")
        pr("        MiniAOT.launch(KERNELS_$p.segfinish, length(q.long), y, yn, ptr, np, MiniAOT.devptr(q.long), length(q.long),")
        pr("                       MiniAOT.devptr(q.kptr), part, ng, c, nc, v, vn)")
        pr("        return nothing")
        pr("    end")
    end
    pr("    _dev_$p(ptr::Ptr{Cdouble}) = reinterpret(Core.LLVMPtr{Float64,1}, ptr)")
    itarg(kind, k, b) = _isrange(b.itr) ? "$(blk(kind, k)).itr" : "(MiniAOT.devptr(g.$(kind)_$k), length(g.$(kind)_$k))"
    L(kind, k, b) = _isrange(b.itr) ? "length($(blk(kind, k)).itr)" : "length(g.$(kind)_$k)"
    common = "x, n, MiniAOT.devptr(g.theta), length(g.theta)"
    callback(name, sig, body) = begin
        pr("    Base.@ccallable function $(p)_$name($sig)::Int64")
        pr("        _valid_$p(id) || return Int64(1)")
        pr("        try")
        pr("            m = MODELS_$p[Int(id)]; g = _gpu_$p(Int(id))")
        pr("            n = m.meta.nvar; x = _dev_$p(xh)")
        print(io, body)
        pr("            MiniAOT.synchronize()")
        pr("            return Int64(0)")
        pr("        catch")
        pr("            return Int64(2)")
        pr("        end")
        pr("    end")
    end
    pr("    # witness of the device tier: $WITNESS = $(DEVICE_NAME)")
    pr("    Base.@ccallable function $(p)_device(id::Int64)::Int64")
    pr("        return _valid_$p(id) ? Int64($WITNESS) : Int64(-1)")
    pr("    end")
    blkcall(kind, k, b, kern, args) = "            MiniAOT.launch(KERNELS_$p.$(kern)_$k, $(L(kind, k, b)), $(blk(kind, k)).f, $(itarg(kind, k, b)), " *
        (kind === :con ? "ExaModels._constraint_dims($(blk(:con, k))), " : "") * "$(L(kind, k, b)), $args)\n"
    objcalls(kern, args) = join([blkcall(:obj, k, b, kern, args) for (k, b) in enumerate(objs)])
    concalls(kern, args) = join([blkcall(:con, k, b, kern, args) for (k, b) in enumerate(cons)])
    # the objective: each block's terms into partial sums, then all of these in one block
    objsum = "            part = MiniAOT.devptr(g.obj.partial); np = g.obj.n\n" * join(
        [
            "            MiniAOT.launch(KERNELS_$p.objrange_$k, ExaModels._npartials($(L(:obj, k, b))) * $(TREE), $(blk(:obj, k)).f, " *
                "$(itarg(:obj, k, b)), $(L(:obj, k, b)), g.obj.poff[$k], part, np, $common)\n"
                for (k, b) in enumerate(objs)
        ]
    ) * "            if np > 0\n" *
        "                MiniAOT.launch(KERNELS_$p.objfinish, $(TREE), MiniAOT.devptr(g.obj.out), 1, part, np)\n" *
        "                unsafe_store!(out, MiniAOT.download(g.obj.out)[1])\n" *
        "            else\n" *
        "                unsafe_store!(out, 0.0)\n" *
        "            end\n"
    # the constraints: a block with one term per row stores it; the terms of any other go into
    # partial sums, and those of all blocks are added by row at the end
    direct(k, b) = blkcall(:con, k, b, "con", "cd, m.meta.ncon, $common")
    summed(k, b) = "            let q = g.row_$k, f = $(blk(:con, k)).f, it = $(itarg(:con, k, b)), perm = MiniAOT.devptr(q.perm), nt = length(q.perm), ng = length(q.gstart)\n" *
        "                MiniAOT.launch(KERNELS_$p.rowshort_$k, q.nshort, f, it, q.nshort, q.poff, perm, nt, part, np, $common)\n" *
        "                MiniAOT.launch(KERNELS_$p.rowrange_$k, ng * $(TREE), f, it, q.poff + q.nshort, perm, nt, " *
        "MiniAOT.devptr(q.gstart), MiniAOT.devptr(q.gstop), ng, part, np, $common)\n" *
        "            end\n"
    consum = "            cd = _dev_$p(ch); MiniAOT.zero!(cd, m.meta.ncon)\n" *
        "            part = MiniAOT.devptr(g.rows.partial); np = g.rows.n\n" * join(
        [
            !(k in shared) ? direct(k, b) :
                !(b isa EM.Constraint) ? summed(k, b) :
                "            if length(g.row_$k.perm) == 0\n" * direct(k, b) * "            else\n" * summed(k, b) * "            end\n"
                for (k, b) in enumerate(cons)
        ]
    ) * (
        isempty(shared) ? "" :
            "            MiniAOT.launch(KERNELS_$p.rowfinish, length(g.rows.rows), cd, m.meta.ncon, part, np, " *
            "MiniAOT.devptr(g.rows.perm), MiniAOT.devptr(g.rows.ptr), MiniAOT.devptr(g.rows.rows), length(g.rows.rows))\n"
    )
    if !buffered
        callback("obj_d", "id::Int64, xh::Ptr{Cdouble}, out::Ptr{Cdouble}", objsum)
        callback(
            "grad_d", "id::Int64, xh::Ptr{Cdouble}, gh::Ptr{Cdouble}",
            "            gd = _dev_$p(gh); MiniAOT.zero!(gd, n); MiniAOT.zero!(MiniAOT.devptr(g.gbuf), length(g.gbuf))\n" *
                objcalls("grad", "MiniAOT.devptr(g.gbuf), length(g.gbuf), $common") *
                "            _gather_$p(gd, n, g.gseg, g.gcoord, g.gbuf)\n"
        )
        callback("cons_d", "id::Int64, xh::Ptr{Cdouble}, ch::Ptr{Cdouble}", consum)
        callback(
            "jac_d", "id::Int64, xh::Ptr{Cdouble}, vh::Ptr{Cdouble}",
            "            jd = _dev_$p(vh); MiniAOT.zero!(jd, m.meta.nnzj)\n" * concalls("jac", "jd, m.meta.nnzj, $common")
        )
        callback(
            "hess_d", "id::Int64, xh::Ptr{Cdouble}, yh::Ptr{Cdouble}, obj_weight::Cdouble, vh::Ptr{Cdouble}",
            "            hd = _dev_$p(vh); MiniAOT.zero!(hd, m.meta.nnzh)\n" *
                objcalls("hessobj", "hd, m.meta.nnzh, $common, obj_weight") *
                concalls("hesscon", "hd, m.meta.nnzh, $common, _dev_$p(yh), m.meta.ncon")
        )
        return String(take!(io))
    end

    # ── buffered subexpressions: the pipeline of ExaModels' KernelAbstractions backend ──
    # Each callback first brings the stage values in θ up to date (oldest stage first); the
    # derivative callbacks then evaluate the blocks into extended buffers and map them onto
    # the model's own derivatives with index programs (`MiniAOT.Seg`, see k_seg).
    K = length(stages)
    st(k) = "m.subexprs[$k]"
    stitr(k) = _isrange(stages[k].itr) ? "$(st(k)).itr" : "(MiniAOT.devptr(bf.st$(k)_itr), length(bf.st$(k)_itr))"
    stL(k) = _isrange(stages[k].itr) ? "length($(st(k)).itr)" : "length(bf.st$(k)_itr)"
    D(b) = "MiniAOT.devptr($b), length($b)"
    sync = join(
        [
            stages[k] isa EM.SubexprSumStage ?
                "            MiniAOT.launch(KERNELS_$p.sumstage, $(st(k)).n, $(D("g.theta")), MiniAOT.devptr(bf.st$(k)_ptr), $(st(k)).n, MiniAOT.devptr(bf.st$(k)_src), MiniAOT.devptr(bf.st$(k)_w), length(bf.st$(k)_src), MiniAOT.devptr(bf.st$(k)_init), x, n, bf.θoff[$k])\n" :
                "            MiniAOT.launch(KERNELS_$p.sync_$k, $(stL(k)), $(st(k)).f, $(stitr(k)), $(stL(k)), $(D("g.theta")), x, n, bf.θoff[$k])\n"
                for k in K:-1:1
        ]
    )
    stagej = "            MiniAOT.zero!(MiniAOT.devptr(bf.stage_ext), length(bf.stage_ext))\n" * join(
        [
            stages[k] isa EM.SubexprSumStage ?
                "            MiniAOT.copy!(MiniAOT.offset(MiniAOT.devptr(bf.stage_ext), bf.o1base[$k]), MiniAOT.devptr(bf.st$(k)_w), length(bf.st$(k)_w))\n" :
                "            MiniAOT.launch(KERNELS_$p.stagej_$k, $(stL(k)), $(st(k)).f, $(stitr(k)), $(stL(k)), $(D("bf.stage_ext")), x, n, $(D("g.theta")), bf.o1base[$k])\n"
                for k in 1:K
        ]
    )
    resolve = "            MiniAOT.zero!(MiniAOT.devptr(bf.res), length(bf.res))\n" *
        "            for i in eachindex(bf.res_copy)\n" *
        "                _seg_$p($(D("bf.res")), bf.res_copy[i], $(D("bf.stage_ext")), $(D("bf.stage_ext")), 0)\n" *
        "                _seg_$p($(D("bf.res")), bf.res_prod[i], $(D("bf.stage_ext")), $(D("bf.res")), 1)\n" *
        "            end\n"
    pre = "            bf = _buf_$p(Int(id))\n" * sync
    callback("obj_d", "id::Int64, xh::Ptr{Cdouble}, out::Ptr{Cdouble}", pre * objsum)
    callback(
        "grad_d", "id::Int64, xh::Ptr{Cdouble}, gh::Ptr{Cdouble}",
        pre * stagej *
            "            MiniAOT.zero!(MiniAOT.devptr(bf.y_ext), length(bf.y_ext)); MiniAOT.zero!(MiniAOT.devptr(g.gbuf), length(g.gbuf))\n" *
            objcalls("grad", "MiniAOT.devptr(g.gbuf), length(g.gbuf), $common") *
            "            _seg_$p($(D("bf.y_ext")), bf.grad_scatter, $(D("g.gbuf")), $(D("g.gbuf")), 0)\n" *
            "            for q in bf.grad_chain\n" *
            "                _seg_$p($(D("bf.y_ext")), q, $(D("bf.y_ext")), $(D("bf.stage_ext")), 1)\n" *
            "            end\n" *
            "            MiniAOT.copy!(_dev_$p(gh), MiniAOT.devptr(bf.y_ext), n)\n"
    )
    callback("cons_d", "id::Int64, xh::Ptr{Cdouble}, ch::Ptr{Cdouble}", pre * consum)
    callback(
        "jac_d", "id::Int64, xh::Ptr{Cdouble}, vh::Ptr{Cdouble}",
        pre * stagej * resolve *
            "            MiniAOT.zero!(MiniAOT.devptr(bf.cons_ext), length(bf.cons_ext))\n" *
            concalls("jac", "$(D("bf.cons_ext")), $common") *
            "            jd = _dev_$p(vh); MiniAOT.zero!(jd, m.meta.nnzj)\n" *
            "            _seg_$p(jd, m.meta.nnzj, bf.jac_copy, $(D("bf.cons_ext")), $(D("bf.cons_ext")), 0)\n" *
            "            _seg_$p(jd, m.meta.nnzj, bf.jac_prod, $(D("bf.cons_ext")), $(D("bf.res")), 1)\n"
    )
    stageh = join(
        [
            (
                    stages[k] isa EM.SubexprSumStage ? "" :
                    "            MiniAOT.launch(KERNELS_$p.stageh_$k, $(stL(k)), $(st(k)).f, $(stitr(k)), $(stL(k)), $(D("bf.hess_ext")), x, n, $(D("g.theta")), MiniAOT.devptr(bf.abuf), MiniAOT.devptr(bf.abuf2), bf.nθ, bf.θoff[$k], bf.o2base[$k])\n"
                ) *
                "            _seg_$p($(D("bf.abuf2")), bf.mu_stage[$k], $(D("bf.hess_ext")), $(D("bf.hess_ext")), 0)\n" *
                "            _seg_$p($(D("bf.abuf")), bf.lam_chain[$k], $(D("bf.abuf")), $(D("bf.stage_ext")), 1)\n" *
                "            _seg_$p($(D("bf.C")), bf.ccopy[$k], $(D("bf.hess_ext")), $(D("bf.hess_ext")), 0)\n" *
                "            _seg_$p($(D("bf.C")), bf.cmul1[$k], $(D("bf.C")), $(D("bf.stage_ext")), 1)\n" *
                "            _seg_$p($(D("bf.C")), bf.cmul2[$k], $(D("bf.C")), $(D("bf.stage_ext")), 1)\n" *
                "            _seg_$p($(D("bf.abuf2")), bf.amul[$k], $(D("bf.C")), $(D("bf.stage_ext")), 2)\n"
                for k in 1:K
        ]
    )
    callback(
        "hess_d", "id::Int64, xh::Ptr{Cdouble}, yh::Ptr{Cdouble}, obj_weight::Cdouble, vh::Ptr{Cdouble}",
        pre * stagej * resolve *
            # λ seeds: σ-weighted objective gradient and y-weighted constraint rows, in θ slots
            "            MiniAOT.zero!(MiniAOT.devptr(bf.abuf), bf.nθ); MiniAOT.zero!(MiniAOT.devptr(g.gbuf), length(g.gbuf))\n" *
            objcalls("gradw", "MiniAOT.devptr(g.gbuf), length(g.gbuf), $common, obj_weight") *
            "            _seg_$p($(D("bf.abuf")), bf.lam_obj, $(D("g.gbuf")), $(D("g.gbuf")), 0)\n" *
            "            MiniAOT.zero!(MiniAOT.devptr(bf.cons_ext), length(bf.cons_ext))\n" *
            concalls("jacw", "$(D("bf.cons_ext")), $common, _dev_$p(yh), m.meta.ncon") *
            "            _seg_$p($(D("bf.abuf")), bf.lam_con, $(D("bf.cons_ext")), $(D("bf.cons_ext")), 0)\n" *
            # the consumers' extended Hessian, and the μ seeds of their dead slots
            "            MiniAOT.zero!(MiniAOT.devptr(bf.abuf2), bf.nθ); MiniAOT.zero!(MiniAOT.devptr(bf.hess_ext), length(bf.hess_ext)); MiniAOT.zero!(MiniAOT.devptr(bf.C), length(bf.C))\n" *
            "            hd = _dev_$p(vh); MiniAOT.zero!(hd, m.meta.nnzh)\n" *
            objcalls("hessobj", "$(D("bf.hess_ext")), $common, obj_weight") *
            concalls("hesscon", "$(D("bf.hess_ext")), $common, _dev_$p(yh), m.meta.ncon") *
            "            _seg_$p($(D("bf.abuf2")), bf.mu_cons, $(D("bf.hess_ext")), $(D("bf.hess_ext")), 0)\n" *
            # stage replays and per-level elimination, newest stage first
            stageh *
            "            for q in bf.hmul\n" *
            "                _seg_$p(hd, m.meta.nnzh, q, $(D("bf.C")), $(D("bf.stage_ext")), 2)\n" *
            "            end\n" *
            "            _rank1_$p(hd, m.meta.nnzh, bf)\n" *
            "            _seg_$p(hd, m.meta.nnzh, bf.hess_copy, $(D("bf.hess_ext")), $(D("bf.hess_ext")), 0)\n"
    )
    return String(take!(io))
end
