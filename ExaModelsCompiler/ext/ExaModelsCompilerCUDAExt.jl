"""
Build-time half of `compile_library(...; device = :cuda)`.

Compiles ExaModels' per-element evaluation (`f(itr[I], x, θ)`, `grpass`, `jrpass`,
`hrpass0`) into PTX kernels, one set per block, and generates the library code that
launches them through the vendored MiniAOT runtime (`src/miniaot.jl`).

Kernels are generic: the block function, its data (a range by value, or a device
pointer and length), constraint dims and every array arrive as arguments.  So the
PTX depends only on TYPES, never on sizes, and one library serves every instance.

CUDA.jl (CUDACore) is used here only.  The public pieces are `GPUCompiler.compile` and
`GPUCompiler.CompilerJob`; `CUDACore.compiler_config` and `CUDACore.methodinstance`
are the only internals touched, and only at build time, so a CUDA.jl change can
break a build loudly but never a compiled library.
"""
module ExaModelsCompilerCUDAExt

using ExaModelsCompiler, ExaModels
using CUDACore
import GPUCompiler
const EM = ExaModels

const LP{T} = Core.LLVMPtr{T, 1}
const PTX_ARCH = v"7.0"     # lowest target; the driver compiles the PTX for newer GPUs
# The PTX ISA version, fixed: left to CUDACore it is the newest the build machine's toolkit
# supports, and a driver older than that toolkit cannot load the library (PTX 9.4 from a
# CUDA 13.2 build fails on a CUDA 13.0 driver). 8.1 is CUDA 12.1's (driver R530 or newer);
# it is the first that allows kernel parameters larger than 4352 bytes, which the kernels of
# models with large merged blocks need.
const PTX_ISA = v"8.1"

# ── device code ─────────────────────────────────────────────────────────────────
@inline _tid() = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
@inline _w(p::LP{T}, n::Int) where {T} = CuDeviceArray{T, 1, CUDACore.AS.Global}(p, (n,))
@inline _it(r::UnitRange{Int}) = r
@inline _it(t::Tuple{LP{T}, Int}) where {T} = _w(t[1], t[2])

# A merged block (ExaModels merges every block of a fixed core into families) keeps its
# nonzero offsets and compressors in each row element, not in the SIMDFunction: read them
# from the element, as ExaModels' own KernelAbstractions kernels (kerg_m, kerj_m, kerh_m) do.
@inline _o1(F, el, I) = EM.offset1(F, I)
@inline _o1(F, el::EM.MergedRow, I) = getfield(el, :o1)
@inline _o2(F, el, I) = EM.offset2(F, I)
@inline _o2(F, el::EM.MergedRow, I) = getfield(el, :o2)

function k_obj(F, it, L::Int, o::LP{Float64}, xp::LP{Float64}, xn::Int, tp::LP{Float64}, tn::Int)
    I = _tid()
    if I <= L
        itr = _it(it); x = _w(xp, xn); θ = _w(tp, tn); out = _w(o, 1)
        @inbounds CUDACore.@atomic out[1] += F(itr[I], x, θ)
    end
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
function k_con(F, it, D, L::Int, cp::LP{Float64}, cn::Int, xp::LP{Float64}, xn::Int, tp::LP{Float64}, tn::Int)
    I = _tid()
    if I <= L
        itr = _it(it); x = _w(xp, xn); θ = _w(tp, tn); c = _w(cp, cn)
        @inbounds CUDACore.@atomic c[EM.offset0(F, itr, I, D)] += F(itr[I], x, θ)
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
function k_scatter(gp::LP{Float64}, gn::Int, bp::LP{Float64}, bn::Int, vp::LP{Int}, pp::LP{Int}, n::Int)
    I = _tid()
    if I <= n
        g = _w(gp, gn); buf = _w(bp, bn); gvar = _w(vp, n); gpos = _w(pp, n)
        @inbounds CUDACore.@atomic g[gvar[I]] += buf[gpos[I]]
    end
    return
end

# ── PTX emission ────────────────────────────────────────────────────────────────
const DRIVER_SYMBOLS = ("vprintf",)          # unresolved externs the driver provides

function _param_bytes(p::AbstractString)
    m = match(r"\.b8\s+\S+\[(\d+)\]", p)
    m !== nothing && return parse(Int, m.captures[1])
    m = match(r"\.param\s+\.(?:u|s|b|f)(\d+)\s", p)
    m !== nothing && return parse(Int, m.captures[1]) ÷ 8
    error("cannot size PTX parameter: $p")
end

"""
    ptx(f, argtypes) -> (entry, state_bytes, ptx)

PTX for `f(argtypes...)`, checked against MiniAOT's calling convention: a leading
kernel-state parameter, then one parameter per non-ghost argument whose size equals
the host type's.  A mismatch here would otherwise be a silent miscompute.
"""
function ptx(f, argtypes::Tuple)
    job = GPUCompiler.CompilerJob(
        CUDACore.methodinstance(typeof(f), Tuple{argtypes...}),
        CUDACore.compiler_config(CUDACore.device(); arch = PTX_ARCH, ptx = PTX_ISA)
    )
    asm, _ = CUDACore.JuliaContext() do ctx
        GPUCompiler.compile(:asm, job)
    end
    for e in eachmatch(r"\.extern[^\n]*?(\w+)\(", asm)
        e.captures[1] in DRIVER_SYMBOLS || error("$(nameof(f)): PTX needs unresolved `$(e.captures[1])`")
    end
    m = match(r"\.entry\s+(\S+)\(([^)]*)\)", asm)
    m === nothing && error("$(nameof(f)): no .entry in PTX")
    params = split(strip(m.captures[2]), ",\n")
    host = [T for T in argtypes if sizeof(T) > 0]
    length(params) == length(host) + 1 ||
        error("$(nameof(f)): $(length(params)) PTX parameters for $(length(host)) arguments + state")
    for (p, T) in zip(params[2:end], host)
        _param_bytes(p) == sizeof(T) || error("$(nameof(f)): PTX parameter `$p` is not sizeof($T) = $(sizeof(T))")
    end
    return String(m.captures[1]), _param_bytes(params[1]), asm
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
    pr("        return _valid_$p(id) ? Int64(1) : Int64(-1)")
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
    cb("obj_d", "id::Int64, xh::Ptr{Cdouble}, out::Ptr{Cdouble}",
       "            unsafe_store!(out, ExaModels.obj(m, x))\n")
    cb("grad_d", "id::Int64, xh::Ptr{Cdouble}, gh::Ptr{Cdouble}",
       "            MiniAOT.htod!(gh, ExaModels.grad!(m, x, zeros(n)))\n")
    cb("cons_d", "id::Int64, xh::Ptr{Cdouble}, ch::Ptr{Cdouble}",
       "            k = m.meta.ncon; k == 0 || MiniAOT.htod!(ch, ExaModels.cons_nln!(m, x, zeros(k)))\n")
    cb("jac_d", "id::Int64, xh::Ptr{Cdouble}, vh::Ptr{Cdouble}",
       "            z = m.meta.nnzj; z == 0 || MiniAOT.htod!(vh, ExaModels.jac_coord!(m, x, zeros(z)))\n")
    cb("hess_d", "id::Int64, xh::Ptr{Cdouble}, yh::Ptr{Cdouble}, obj_weight::Cdouble, vh::Ptr{Cdouble}",
       "            z = m.meta.nnzh; y = MiniAOT.dtoh(yh, m.meta.ncon)\n" *
       "            z == 0 || MiniAOT.htod!(vh, ExaModels.hess_coord!(m, x, y, zeros(z); obj_weight = obj_weight))\n")
    return String(take!(io))
end

function ExaModelsCompiler._device_source(::Val{:cuda}, p::AbstractString, probe)
    probe isa EM.ExaModelWithOracle && return _host_fallback_source(p)
    objs, cons = probe.objs, probe.cons
    (objs isa Tuple && cons isa Tuple) || error(
        "`$p`: device = :cuda needs the model's blocks stored as a Tuple; this model " *
            "has too many blocks for that ($(length(objs)) objective, $(length(cons)) constraint)"
    )
    # Buffered subexpressions are evaluated in stages on the host before the blocks; the
    # device tier has no such pass, so it would evaluate the blocks on stale values.
    probe.subexprs === () || error(
        "`$p`: device = :cuda does not support buffered subexpressions (`add_expr(...; buffered = Val(true))`)"
    )
    V = (LP{Float64}, Int)                          # a vector argument: pointer, length
    kernels = Tuple{String, Any, Tuple}[]
    for (k, b) in enumerate(objs)
        F = typeof(b.f); IT = _itrtype(b.itr)
        push!(kernels, ("obj_$k", k_obj, (F, IT, Int, LP{Float64}, V..., V...)))
        push!(kernels, ("grad_$k", k_grad, (F, IT, Int, V..., V..., V...)))
        push!(kernels, ("hessobj_$k", k_hessobj, (F, IT, Int, V..., V..., V..., Float64)))
    end
    for (k, b) in enumerate(cons)
        F = typeof(b.f); IT = _itrtype(b.itr); D = typeof(EM._constraint_dims(b))
        push!(kernels, ("con_$k", k_con, (F, IT, D, Int, V..., V..., V...)))
        push!(kernels, ("jac_$k", k_jac, (F, IT, D, Int, V..., V..., V...)))
        push!(kernels, ("hesscon_$k", k_hesscon, (F, IT, D, Int, V..., V..., V..., V...)))
    end
    push!(kernels, ("scatter", k_scatter, (V..., V..., LP{Int}, LP{Int}, Int)))

    io = IOBuffer()
    pr(s...) = println(io, s...)
    pr("    # ── device tier for `$p` (ExaModelsCompilerCUDAExt; PTX $(PTX_ISA) for sm_$(PTX_ARCH.major)$(PTX_ARCH.minor)+) ──")
    pr("    module KERNELS_$p")
    pr("    import ..MiniAOT")
    for (name, f, args) in kernels
        entry, sb, asm = ptx(f, args)
        pr("    const $name = MiniAOT.Kernel($(repr(entry)), $sb, $(repr(asm)))")
    end
    pr("    end")
    # Per-instance device state.  Block data types are read off the instance type,
    # so nothing here names a type the generated module cannot see.
    arrblocks = [(kind, k) for (kind, list) in ((:obj, objs), (:con, cons)) for (k, b) in enumerate(list) if !_isrange(b.itr)]
    blk(kind, k) = kind === :obj ? "m.objs[$k]" : "m.cons[$k]"
    pr("    const _MT_$p = eltype(typeof(MODELS_$p))")
    pr("    _itrT_$p(B) = eltype(fieldtype(B, :itr))")
    pr("    mutable struct GPU_$(p)_T")
    pr("        theta::MiniAOT.Buffer{Float64}; out::MiniAOT.Buffer{Float64}; gbuf::MiniAOT.Buffer{Float64}")
    pr("        gvar::MiniAOT.Buffer{Int}; gpos::MiniAOT.Buffer{Int}")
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
    pr("        GPU_$(p)_T(MiniAOT.Buffer(Vector{Float64}(m.θ)), MiniAOT.Buffer{Float64}(1), MiniAOT.Buffer{Float64}(nb),")
    pr(
        "                  MiniAOT.Buffer(Int[first(q) for q in gs]), MiniAOT.Buffer(Int[last(q) for q in gs])",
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
    pr("    # witness of the device tier: 1 = CUDA, device 0, primary context")
    pr("    Base.@ccallable function $(p)_device(id::Int64)::Int64")
    pr("        return _valid_$p(id) ? Int64(1) : Int64(-1)")
    pr("    end")
    b_obj = join(["            MiniAOT.launch(KERNELS_$p.obj_$k, $(L(:obj, k, b)), $(blk(:obj, k)).f, $(itarg(:obj, k, b)), $(L(:obj, k, b)), MiniAOT.devptr(g.out), $common)\n" for (k, b) in enumerate(objs)])
    callback(
        "obj_d", "id::Int64, xh::Ptr{Cdouble}, out::Ptr{Cdouble}",
        "            MiniAOT.zero!(MiniAOT.devptr(g.out), 1)\n" * b_obj *
            "            unsafe_store!(out, MiniAOT.download(g.out)[1])\n"
    )
    b_grad = join(["            MiniAOT.launch(KERNELS_$p.grad_$k, $(L(:obj, k, b)), $(blk(:obj, k)).f, $(itarg(:obj, k, b)), $(L(:obj, k, b)), MiniAOT.devptr(g.gbuf), length(g.gbuf), $common)\n" for (k, b) in enumerate(objs)])
    callback(
        "grad_d", "id::Int64, xh::Ptr{Cdouble}, gh::Ptr{Cdouble}",
        "            gd = _dev_$p(gh); MiniAOT.zero!(gd, n); MiniAOT.zero!(MiniAOT.devptr(g.gbuf), length(g.gbuf))\n" * b_grad *
            "            MiniAOT.launch(KERNELS_$p.scatter, length(g.gvar), gd, n, MiniAOT.devptr(g.gbuf), length(g.gbuf), MiniAOT.devptr(g.gvar), MiniAOT.devptr(g.gpos), length(g.gvar))\n"
    )
    b_con = join(["            MiniAOT.launch(KERNELS_$p.con_$k, $(L(:con, k, b)), $(blk(:con, k)).f, $(itarg(:con, k, b)), ExaModels._constraint_dims($(blk(:con, k))), $(L(:con, k, b)), cd, m.meta.ncon, $common)\n" for (k, b) in enumerate(cons)])
    callback(
        "cons_d", "id::Int64, xh::Ptr{Cdouble}, ch::Ptr{Cdouble}",
        "            cd = _dev_$p(ch); MiniAOT.zero!(cd, m.meta.ncon)\n" * b_con
    )
    b_jac = join(["            MiniAOT.launch(KERNELS_$p.jac_$k, $(L(:con, k, b)), $(blk(:con, k)).f, $(itarg(:con, k, b)), ExaModels._constraint_dims($(blk(:con, k))), $(L(:con, k, b)), jd, m.meta.nnzj, $common)\n" for (k, b) in enumerate(cons)])
    callback(
        "jac_d", "id::Int64, xh::Ptr{Cdouble}, vh::Ptr{Cdouble}",
        "            jd = _dev_$p(vh); MiniAOT.zero!(jd, m.meta.nnzj)\n" * b_jac
    )
    b_hess = join(
        vcat(
            ["            MiniAOT.launch(KERNELS_$p.hessobj_$k, $(L(:obj, k, b)), $(blk(:obj, k)).f, $(itarg(:obj, k, b)), $(L(:obj, k, b)), hd, m.meta.nnzh, $common, obj_weight)\n" for (k, b) in enumerate(objs)],
            ["            MiniAOT.launch(KERNELS_$p.hesscon_$k, $(L(:con, k, b)), $(blk(:con, k)).f, $(itarg(:con, k, b)), ExaModels._constraint_dims($(blk(:con, k))), $(L(:con, k, b)), hd, m.meta.nnzh, $common, _dev_$p(yh), m.meta.ncon)\n" for (k, b) in enumerate(cons)]
        )
    )
    callback(
        "hess_d", "id::Int64, xh::Ptr{Cdouble}, yh::Ptr{Cdouble}, obj_weight::Cdouble, vh::Ptr{Cdouble}",
        "            hd = _dev_$p(vh); MiniAOT.zero!(hd, m.meta.nnzh)\n" * b_hess
    )
    return String(take!(io))
end

end # module
