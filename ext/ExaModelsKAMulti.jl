# Kernels of the constraint terms with several outputs (src/multi.jl). The value of output k
# of element i is entry (k - 1) * n + i of the block's partial sums, and `aug_finish!` adds
# them to their rows with those of the other augmentations.

struct MultiPlan
    poff::Int
end
@kernel function kermrows!(sparsity, @Const(h), @Const(itr), @Const(oa), @Const(n))
    I = @index(Global)
    r = ExaModels._mrows(h.f, h.dims, itr, I)
    ExaModels._mspread(r, oa + I, n) do row, at
        @inbounds sparsity[at] = (row, at)
    end
end
_conaug_rows!(backend, sparsity, con::ExaModels.MultiAugmentation) =
    (n = length(con.itr); n == 0 ? nothing : kermrows!(backend)(sparsity, con.f, con.itr, con.oa, n; ndrange = n))
function _block_plan(con::ExaModels.MultiAugmentation, backend, x0, rows_host, chunk_rows, reset)
    poff = length(chunk_rows)
    append!(chunk_rows, view(rows_host, (con.oa + 1):(con.oa + length(con.itr) * length(con.f.f))))
    return MultiPlan(poff)
end

@kernel function kermf!(partial, @Const(h), @Const(itr), @Const(x), @Const(θ), @Const(poff), @Const(n))
    I = @index(Global)
    ExaModels._mspread(ExaModels._mvalues(h.f, (@inbounds itr[I]), x, θ), poff + I, n) do v, at
        @inbounds partial[at] = v
    end
end
@kernel function kermjv!(partial, @Const(h), @Const(itr), @Const(x), @Const(θ), @Const(v), @Const(poff), @Const(n))
    I = @index(Global)
    ExaModels._mspread(ExaModels._mdirectional(h, (@inbounds itr[I]), x, θ, v), poff + I, n) do d, at
        @inbounds partial[at] = d
    end
end
_aug_chunks!(backend, partial, b::MultiPlan, con, x, θ) =
    (n = length(con.itr); n == 0 || kermf!(backend)(partial, con.f, con.itr, x, θ, b.poff, n; ndrange = n); nothing)
_aug_jv_chunks!(backend, partial, b::MultiPlan, con, x, θ, v) =
    (n = length(con.itr); n == 0 || kermjv!(backend)(partial, con.f, con.itr, x, θ, v, b.poff, n; ndrange = n); nothing)

@kernel function kermj!(y1, y2, @Const(h), @Const(itr), @Const(x), @Const(θ), @Const(adj))
    I = @index(Global)
    ExaModels._mjac!(y1, y2, h, itr, I, x, θ, adj)
end
@kernel function kermh!(y1, y2, @Const(h), @Const(itr), @Const(x), @Const(θ), @Const(adj))
    I = @index(Global)
    ExaModels._mhess!(y1, y2, h, itr, I, x, θ, adj)
end
ExaModels.sjacobian!(backend::B, y1, y2, f::ExaModels.MultiAugmentation, x, θ, adj) where {B <: KernelAbstractions.Backend} =
    isempty(f.itr) ? nothing : kermj!(backend)(y1, y2, f.f, f.itr, x, θ, adj; ndrange = length(f.itr))
_multi_hess!(backend, y1, y2, f, x, θ, adj) =
    isempty(f.itr) ? nothing : kermh!(backend)(y1, y2, f.f, f.itr, x, θ, adj; ndrange = length(f.itr))
ExaModels.shessian!(backend::B, y1, y2, f::ExaModels.MultiAugmentation, x, θ, adj, adj2) where {B <: KernelAbstractions.Backend} =
    _multi_hess!(backend, y1, y2, f, x, θ, adj)
ExaModels.shessian!(
    backend::B, y1, y2, f::ExaModels.MultiAugmentation, x, θ, adj::V, adj2,
) where {B <: KernelAbstractions.Backend, V <: AbstractVector} = _multi_hess!(backend, y1, y2, f, x, θ, adj)
