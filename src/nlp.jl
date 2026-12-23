abstract type AbstractVariable end
abstract type AbstractParameter end
abstract type AbstractConstraint end
abstract type AbstractObjective end


"""
    Variable

A handle to a block of optimization variables added to an [`ExaCore`](@ref) via
[`add_var`](@ref) / [`@add_var`](@ref). Use indexing (e.g. `x[i]`) to reference
individual entries in objective and constraint expressions. Retrieve solution
values with [`solution`](@ref). An optional `tag` field carries user-defined
metadata (e.g. scenario identifiers for two-stage models).
"""
# `length` and `offset` were both typed `O`.  They are both `Int` in an ordinary
# core, but a block declared as `arg.N` has a deferred length sitting next to a
# concrete offset (or vice versa), so they need separate parameters.  `L` is
# appended rather than inserted, keeping `Variable{S,O,<:SomeTag}` aliases
# (two_stage.jl) matching as before.
struct Variable{S, O, T, L} <: AbstractVariable
    size::S
    length::L
    offset::O
    name::Symbol
    tag::T
end
Base.show(io::IO, v::AbstractVariable) = print(
    io,
    """
    Variable

      $(v.name) ∈ R^{$(join(size(v.size), " × "))}
    """,
)

"""
    Expression

A subexpression created by [`add_expr`](@ref) / [`@add_expr`](@ref).
When indexed (e.g. `s[i]`), the expression is substituted directly into the
enclosing objective or constraint — no auxiliary variables or equality constraints
are introduced, and the tree is spliced at every use site.  Use `Expression` to
share common sub-expressions across multiple objectives or constraints; for
deeply nested or widely shared ones see [`BufferedExpression`](@ref). An optional
`tag` field carries user-defined metadata.
"""
struct Expression{S, F, I, T, L}
    size::S
    length::L
    f::F           # The generator function
    iter::I        # The collected iterator (for indexing)
    tag::T
end
Base.show(io::IO, s::Expression) = _show_expression(io, s)
function _show_expression(io::IO, s::Expression)
    expr = try
        _expr_string(s.f)
    catch
        "(?)"
    end
    return print(
        io,
        """
        Subexpression (reduced)

          s ∈ R^{$(join(size(s.size), " × "))}
          s(x,i) = $expr
        """,
    )
end

"""
    BufferedExpression

A subexpression created by [`add_expr`](@ref) / [`@add_expr`](@ref) with
`buffered = true`.  Unlike [`Expression`](@ref), indexing does NOT splice the
subexpression tree into the enclosing objective or constraint: each element is
evaluated once per model evaluation into a dedicated θ slot, and consumers
reference the slot through a shallow [`SubexprNode`](@ref) leaf.  This keeps
compilation cost additive in the nesting depth of expression trees.

Supports the NLPModels evaluation API through second order, including
`hprod!`, on the host and on KernelAbstractions backends; `jprod_nln!` and
`jtprod_nln!` are host-only for models with buffered subexpressions.  Not
compatible with oracles or `ExaModel(c; prod = true)`.
"""
struct BufferedExpression{S, F, T}
    size::S
    length::Int
    offset::Int    # θ offset: element k's value lives at θ[offset + k]
    f::F           # the generator function (kept for display)
    tag::T
end
function Base.show(io::IO, s::BufferedExpression)
    expr = try
        _expr_string(s.f(DataSource()))
    catch
        "(?)"
    end
    return print(
        io,
        """
        Subexpression (buffered)

          s ∈ R^{$(join(size(s.size), " × "))}
          s(x,i) = $expr
        """,
    )
end

"""
    Parameter

A handle to a block of model parameters added to an [`ExaCore`](@ref) via
[`add_par`](@ref) / [`@add_par`](@ref). Parameter values can be updated at any
time with [`set_value!`](@ref) without rebuilding the model. Use indexing
(e.g. `θ[i]`) to embed parameter values in expressions. An optional `tag` field
carries user-defined metadata.
"""
struct Parameter{S, O, T, L} <: AbstractParameter
    size::S
    length::L
    offset::O
    tag::T
end
Base.show(io::IO, v::Parameter) = print(
    io,
    """
    Parameter

      θ ∈ R^{$(join(size(v.size), " × "))}
    """,
)

"""
    Objective

An objective term group added to an [`ExaCore`](@ref) via [`add_obj`](@ref) /
[`@add_obj`](@ref). All `Objective` objects in a core are summed at evaluation time
to form the total objective value.
"""
struct Objective{F, I} <: AbstractObjective
    f::F
    itr::I
end
function Base.show(io::IO, v::Objective)
    expr = try
        _expr_string(v.f.f)
    catch
        "(?)"
    end
    return print(
        io,
        """
        Objective

          ∑_{i ∈ I} f(x,i)

          f(x,i) = $expr

          where |I| = $(length(v.itr))
        """,
    )
end


"""
    Constraint

A block of constraints added to an [`ExaCore`](@ref) via [`add_con`](@ref) /
[`@add_con`](@ref). Each element of the iterator corresponds to one constraint row.
Row `k` of this block maps to global constraint index `offset + k`. Dual
solution values can be retrieved with [`multipliers`](@ref). An optional `tag`
field carries user-defined metadata.
"""
struct Constraint{F, I, O, S, T} <: AbstractConstraint
    f::F
    itr::I
    offset::O
    size::S
    tag::T
end
function Base.show(io::IO, v::Constraint)
    expr = try
        _expr_string(v.f.f)
    catch
        "(?)"
    end
    return print(
        io,
        """
        Constraint

          g♭ ≤ [g(x,i)]_{i ∈ I} ≤ g♯

          g(x,i) = $expr

          where |I| = $(length(v.itr))
        """,
    )
end

"""
    ConstraintAugmentation

An augmentation layer added to an existing [`Constraint`](@ref) via
[`add_con!`](@ref) / [`@add_con!`](@ref). Each element of the iterator yields an
`idx => expr` pair: `expr` is accumulated into the constraint row identified
by `idx` at evaluation time. Multiple `ConstraintAugmentation` objects can be stacked on
the same base constraint to aggregate contributions from several data sources
(e.g. summing arc flows into nodal balance constraints). An optional `tag` field
carries user-defined metadata.
"""
struct ConstraintAugmentation{F, I, D, T, OA} <: AbstractConstraint
    f::F
    itr::I
    oa::OA
    dims::D  # dimensions of the original constraint (for Pair{Tuple} offset computation)
    tag::T
end

function Base.show(io::IO, v::ConstraintAugmentation)
    expr = try
        _expr_string(v.f.f)
    catch
        "(?)"
    end
    return print(
        io,
        """
        Constraint Augmentation

          g♭ ≤ (...) + ∑_{i ∈ I} h(x,i) ≤ g♯

          h(x,i) = $expr

          where |I| = $(length(v.itr))
        """,
    )
end

"""
    ConstraintSlot{C, I}

A lightweight handle returned by `getindex` on a [`Constraint`](@ref) or
[`ConstraintAugmentation`](@ref).  When added to an expression node via `+`,
it produces a `Pair(idx, expr)` suitable for constraint augmentation.

This enables the `g[idx] += expr for ...` syntactic sugar:
```julia
c, _ = add_con!(c, g[i] += sin(x[i]) for i in 1:N)
```
"""
struct ConstraintSlot{C, I}
    con::C
    idx::I
end

_host_block(b::Objective) = Objective(b.f, _host_array(b.itr))
_host_block(b::Constraint) = Constraint(b.f, _host_array(b.itr), b.offset, b.size, b.tag)
_host_block(b::ConstraintAugmentation) =
    ConstraintAugmentation(b.f, _host_array(b.itr), b.oa, b.dims, b.tag)


"""
    ConAugPair{C, P}

Carries a constraint reference (`con`) alongside its `Pair(idx, expr)` during
the probe phase of `add_con!(core, g[i] += expr for ...)`.  The `replace_T`
method unwraps to the inner `Pair`, so `SIMDFunction` stores a plain `Pair`
and all existing `offset0` dispatches remain unchanged.
"""
struct ConAugPair{C, P}
    con::C
    pair::P
end

# Unwrap to the inner Pair when SIMDFunction does type-conversion on literals.
# After this, SIMDFunction.f is a plain Pair — no new offset0 dispatches needed.
@inline replace_T(t, cap::ConAugPair) = replace_T(t, cap.pair)

# For 1D constraints: single index, adjusted for the range start (always
# computes i - (s-1) for a uniform return type regardless of start value).
Base.getindex(c::Constraint, i) = begin
    s = _start(c.size[1])
    ConstraintSlot(c, i - (s - 1))
end
# For multi-dim constraints: tuple indices, adjust each for its range start.
# Uses recursive tuple construction (not ntuple) for GPU compatibility.
Base.getindex(c::Constraint, idx::Vararg{Any, N}) where {N} =
    ConstraintSlot(c, _adjust_tuple(idx, c.size))
Base.getindex(c::ConstraintAugmentation, idx...) =
    ConstraintSlot(c, idx)

Base.:+(slot::ConstraintSlot, expr::AbstractNode) = ConAugPair(slot.con, Pair(slot.idx, expr))
Base.:+(expr::AbstractNode, slot::ConstraintSlot) = ConAugPair(slot.con, Pair(slot.idx, expr))
Base.:+(slot::ConstraintSlot, expr::Real) = ConAugPair(slot.con, Pair(slot.idx, Null(expr)))
Base.:+(expr::Real, slot::ConstraintSlot) = ConAugPair(slot.con, Pair(slot.idx, Null(expr)))
Base.:-(slot::ConstraintSlot, expr::AbstractNode) = ConAugPair(slot.con, Pair(slot.idx, -expr))
Base.:-(slot::ConstraintSlot, expr::Real) = ConAugPair(slot.con, Pair(slot.idx, Null(-expr)))
Base.setindex!(::Constraint, val, idx...) = val
Base.setindex!(::ConstraintAugmentation, val, idx...) = val

# Recursive tuple adjustment — avoids ntuple/getindex(::Tuple,::Int) for GPU compat.
# `dims` is the constraint's size tuple (ints or ranges); _start extracts the start.
@inline _adjust_tuple(idx::Tuple{}, dims::Tuple{}) = ()
@inline _adjust_tuple(idx::Tuple, dims::Tuple) = begin
    s = _start(first(dims))
    (_con_adjust(first(idx), s), _adjust_tuple(Base.tail(idx), Base.tail(dims))...)
end

# Adjust a single index for the range start.
# Always computes idx - (start-1) for a uniform return type (type-stable).
# Literal integers are wrapped in Constant so they remain callable by `coord`.
@inline _con_adjust(idx, start) = idx - (start - 1)
@inline _con_adjust(idx::Integer, start) = Constant(idx - start + 1)

abstract type AbstractExaCore{T, VT, B, S} end

"""
    ExaCore([array_eltype::Type; backend = nothing, concrete = Val(false), minimize = true, name = :Generic])

Creates an intermediate data object `ExaCore`, which later can be used for creating an `ExaModel`

By default (`concrete = Val(false)`) the core accumulates model blocks in
type-erased storage, so its type does not change as blocks are added and the
model can be built — and rebuilt — without recompiling at every step. Pass
`concrete = Val(true)` to keep every block in the core's type instead, which
is what AOT compilation (`juliac --trim=safe`) requires. `concrete =
Val(:erased)` stores blocks as the default does and also erases the expression
type from the handles `add_obj`, `add_con`, `add_con!` and (non-buffered,
non-lifted) `add_expr` return, which keeps
the caller's own code cheap to compile when it holds many handles; it is not
compatible with `juliac --trim=safe`. All modes produce the same `ExaModel`.

## Example
```jldoctest
julia> using ExaModels

julia> c = ExaCore()
An ExaCore

  Float type: ...................... Float64
  Array type: ...................... Vector{Float64}
  Backend: ......................... Nothing

  number of objective patterns: .... 0
  number of constraint patterns: ... 0

julia> c = ExaCore(Float32)
An ExaCore

  Float type: ...................... Float32
  Array type: ...................... Vector{Float32}
  Backend: ......................... Nothing

  number of objective patterns: .... 0
  number of constraint patterns: ... 0

julia> using CUDA

julia> c = ExaCore(Float32; backend = CUDABackend())
An ExaCore

  Float type: ...................... Float32
  Array type: ...................... CUDACore.CuArray{Float32, 1, CUDACore.DeviceMemory}
  Backend: ......................... CUDACore.CUDAKernels.CUDABackend

  number of objective patterns: .... 0
  number of constraint patterns: ... 0
```
"""
# The counters and the six vectors after `x0` each carry their own type
# parameter, and `VT` is no longer constrained to `AbstractVector{T}`.  Nothing
# changes for an ordinary core — every one of them resolves to `Int` and to the
# backend's vector type exactly as before.  The looseness exists so that a core
# built against an [`ArgSource`](@ref) can hold deferred values (`nvar = arg.N`,
# `x0 = <pending append>`) until `ExaModel(core, argvals)` instantiates them.
#
# The new parameters are appended, so existing partial parameterizations
# (`ExaCore{T}`, `ExaCore{T,VT,B}`, the no-oracle signature below) still match.
# `T` is now passed explicitly at construction: it used to be recovered from the
# `VT <: AbstractVector{T}` bound, and no field carries it on its own.
struct ExaCore{
        T, VT, B, S, V, P, O, C, R, OR, SOR, EV, SE,
        NV, NP, NC, NCA, NO, NZC, NZG, NZJ, NZH,
        TH, LV, UV, Y0, LC, UC, NARGS,
    } <: AbstractExaCore{T, VT, B, S}
    name::Symbol
    backend::B
    var::V
    par::P
    obj::O
    cons::C
    subexprs::SE               # Tuple of stages (SubexprStage / SubexprSumStage), newest first
    nvar::NV
    npar::NP
    ncon::NC
    nconaug::NCA
    nobj::NO
    nnzc::NZC
    nnzg::NZG
    nnzj::NZJ
    nnzh::NZH
    x0::VT
    θ::TH
    lvar::LV
    uvar::UV
    y0::Y0
    lcon::LC
    ucon::UC
    minimize::Bool
    tag::S  # For storing variable/constraint tag (e.g., scenario tag for two-stage models)
    refs::R
    oracles::OR                # Tuple of VectorNonlinearOracle
    scalar_oracles::SOR        # Tuple of ScalarNonlinearOracle
    evals::EV                  # Tuple of OracleEvaluator (augment pre-existing constraint rows)
    # How many `ArgSource` placeholders this core was built against, as a
    # `Val{N}`.  Zero-size, so it costs nothing to carry, and it puts the arity
    # in the *type* — which is the point: whether a core is a recipe, and how
    # many values instantiating it needs, both become dispatch rather than a
    # scan over field values.  It is a declaration made at construction, not a
    # proof about the contents; see `_assert_instantiated`.
    nargs::NARGS
end

# Julia only auto-generates the fully-parameterized and the fully-inferred
# constructors, so `ExaCore{T}(fields...)` needs writing out.  `T` is the one
# parameter no field determines; every other is read off the arguments.
@inline ExaCore{T}(
    name::Symbol,
    backend::B,
    var::V,
    par::P,
    obj::O,
    cons::C,
    subexprs::SE,
    nvar::NV,
    npar::NP,
    ncon::NC,
    nconaug::NCA,
    nobj::NO,
    nnzc::NZC,
    nnzg::NZG,
    nnzj::NZJ,
    nnzh::NZH,
    x0::VT,
    θ::TH,
    lvar::LV,
    uvar::UV,
    y0::Y0,
    lcon::LC,
    ucon::UC,
    minimize::Bool,
    tag::S,
    refs::R,
    oracles::OR,
    scalar_oracles::SOR,
    evals::EV,
    nargs::NARGS,
) where {
    T, VT, B, S, V, P, O, C, R, OR, SOR, EV, SE,
    NV, NP, NC, NCA, NO, NZC, NZG, NZJ, NZH, TH, LV, UV, Y0, LC, UC, NARGS,
} =
    ExaCore{
    T, VT, B, S, V, P, O, C, R, OR, SOR, EV, SE,
    NV, NP, NC, NCA, NO, NZC, NZG, NZJ, NZH, TH, LV, UV, Y0, LC, UC, NARGS,
}(
    name, backend, var, par, obj, cons, subexprs,
    nvar, npar, ncon, nconaug, nobj, nnzc, nnzg, nnzj, nnzh,
    x0, θ, lvar, uvar, y0, lcon, ucon,
    minimize, tag, refs, oracles, scalar_oracles, evals, nargs,
)

@inline function _exa_core(
        ::Type{T}
        ;
        name = :Generic,
        backend = nothing,
        var = (),
        par = (),
        obj = (),
        cons = (),
        subexprs = (),
        nvar = 0,
        npar = 0,
        ncon = 0,
        nconaug = 0,
        nobj = 0,
        nnzc = 0,
        nnzg = 0,
        nnzj = 0,
        nnzh = 0,
        x0 = convert_array(zeros(default_T(backend), 0), backend),
        θ = similar(x0, 0),
        lvar = similar(x0),
        uvar = similar(x0),
        y0 = similar(x0),
        lcon = similar(x0),
        ucon = similar(x0),
        minimize = true,
        tag = nothing,
        refs = (;),
        oracles = (),
        scalar_oracles = (),
        evals = (),
        nargs = Val(0),
    ) where {T}

    return ExaCore{T}(
        name,
        backend,
        var,
        par,
        obj,
        cons,
        subexprs,
        nvar,
        npar,
        ncon,
        nconaug,
        nobj,
        nnzc,
        nnzg,
        nnzj,
        nnzh,
        x0,
        θ,
        lvar,
        uvar,
        y0,
        lcon,
        ucon,
        minimize,
        tag,
        refs,
        oracles,
        scalar_oracles,
        evals,
        nargs,
    )
end

# `concrete` selects how the core accumulates blocks. `Val(false)` — the
# default — accumulates into `Vector{Any}`: the core's type stops changing on
# each `add_*`, so the builder compiles once instead of once per block and the
# model can be rebuilt without recompiling in every step. `Val(true)` keeps
# every block in the core's type instead, which is what `juliac --trim=safe`
# needs. `ExaModel` concretizes a `Vector{Any}` core at entry (`_concretize`),
# so both modes produce the same `ExaModel` and the same AD kernels.

@inline function ExaCore(
        ::Type{T}; backend = nothing, concrete = nothing, nargs = Val(0), kwargs...,
    ) where {T <: AbstractFloat}
    return _with_args(
        _exa_core_from_x0(
            convert_array(zeros(T, 0), backend), backend;
            nargs,
            var = _storage(concrete), par = _storage(concrete),
            obj = _storage(concrete), cons = _storage(concrete),
            refs = _refs_storage(concrete), kwargs...,
        ),
        nargs,
    )
end
@inline function ExaCore(; backend = nothing, concrete = nothing, nargs = Val(0), kwargs...)
    return ExaCore(default_T(backend); backend, concrete, nargs, kwargs...)
end

"""
    _with_args(core, ::Val{N})

The core alone when `N == 0`, or the core followed by `N` distinct
[`ArgSource`](@ref) placeholders:

```julia
core                = ExaCore()                   # Val(0) — unchanged behaviour
core, N             = ExaCore(nargs = Val(1))
core, N, data       = ExaCore(nargs = Val(2))
```

`N == 0` *is* the "not a recipe" case, so a separate boolean would say nothing
this does not.  The placeholders are numbered in the order returned, and
`ExaModel(core, a...)` consumes the concrete objects in that same order.
`ntuple` over a `Val` keeps the arity in the type, so how many values come back
is known statically and destructuring stays inferable.
"""
@inline _with_args(core, ::Val{0}) = core
@inline _with_args(core, ::Val{N}) where {N} =
    (core, ntuple(k -> ArgSource{k}(), Val(N))...)

# `T` used to be recovered from the `VT <: AbstractVector{T}` bound, i.e. it was
# `eltype(x0)` — NOT the requested float type.  The two differ on backends that
# promote (Metal turns Float64 into Float32), so the core's `T` is still taken
# from the realised `x0` rather than from the caller's request.

# --- accumulator storage -----------------------------------------------------
# `_prep` appends a block to `var`/`par`/`obj`/`cons`; `_materialize` turns the
# accumulator back into the concrete tuple `ExaModel` needs. Tuple storage puts
# every block in the core's TYPE, so the type changes on each `add_*` and the
# builder is recompiled for each one. `Vector{Any}` storage keeps the type
# constant and defers the concrete tuple to a single `_materialize` call.
@inline _prep(t::Tuple, x) = (x, t...)
@inline _prep(v::Vector{Any}, x) = pushfirst!(copy(v), x)

@inline _materialize(t::Tuple) = t
@inline _materialize(v::Vector{Any}) = (v...,)

# Storage selected by the `concrete` keyword. Called once per accumulator so
# the four never alias the same vector.
@inline _storage(::Nothing) = Any[]
@inline _storage(::Val{true}) = ()
@inline _storage(::Val{false}) = Any[]

# refs storage: in non-concrete mode named blocks accumulate in a Vector{Pair}
# rather than a NamedTuple, because a NamedTuple ref carries the named block's
# entire type in the core's type and every later add_* would be inferred
# against a core type that grows with each name.  `_concretize` builds the
# NamedTuple once, which is what `model.name`, `get_vars`/`get_cons` and
# recipes read; concrete mode (`Val(true)`) keeps the NamedTuple throughout.
@inline _refs_storage(::Nothing) = Pair{Symbol, Any}[]
@inline _refs_storage(::Val{true}) = (;)
@inline _refs_storage(::Val{false}) = Pair{Symbol, Any}[]

# `concrete = Val(:erased)`: dynamic storage, and the block handles returned to
# the caller (`Expression`, `Objective`, `Constraint`, `ConstraintAugmentation`) carry `Any`
# in place of their expression type. The core itself keeps every block fully
# typed, so the model and its kernels are unchanged; only the caller's code
# stops being inferred against expression trees. A model builder that bundles
# many handles (a NamedTuple of units, say) otherwise carries every tree in
# its type, and inference cost grows with that type. Each `add_*` then reaches
# the concrete tree once, through a runtime dispatch. Not for
# `juliac --trim=safe`, which needs the caller's code fully inferred.
struct ErasedRefs
    v::Vector{Pair{Symbol, Any}}
end
@inline _storage(::Val{:erased}) = Any[]
@inline _refs_storage(::Val{:erased}) = ErasedRefs(Pair{Symbol, Any}[])
@inline _materialize_refs(r::ErasedRefs) = (; r.v...)

@inline _user_handle(refs, x) = x
_user_handle(::ErasedRefs, x::Expression) =
    Expression{typeof(x.size), Any, typeof(x.iter), typeof(x.tag), typeof(x.length)}(
    x.size, x.length, x.f, x.iter, x.tag
)
_user_handle(::ErasedRefs, x::Objective) = Objective{Any, typeof(x.itr)}(x.f, x.itr)
_user_handle(::ErasedRefs, x::Constraint) =
    Constraint{Any, typeof(x.itr), typeof(x.offset), typeof(x.size), typeof(x.tag)}(
    x.f, x.itr, x.offset, x.size, x.tag
)
_user_handle(::ErasedRefs, x::ConstraintAugmentation) =
    ConstraintAugmentation{Any, typeof(x.itr), typeof(x.dims), typeof(x.tag), typeof(x.oa)}(
    x.f, x.itr, x.oa, x.dims, x.tag
)

@inline _materialize_refs(nt::NamedTuple) = nt
@inline _materialize_refs(v::Vector{Pair{Symbol, Any}}) = (; v...)

# Rebuild a `Vector{Any}`-storage core with tuple accumulators. The blocks
# inside the vectors are already concretely typed — only the container is
# erased — so this recovers a core indistinguishable from one built with
# `concrete = Val(true)`. Every `ExaModel` entry point calls this first, so
# downstream consumers (`build_extension`, the oracle build, `instantiate`)
# only ever see tuple storage. Identity on a tuple core by dispatch, which
# keeps the `Val(true)` path fully inferable for `juliac --trim=safe`.
@inline _concretize(c::ExaCore) = _concretize(c, c.var, c.par, c.obj, c.cons)
@inline _concretize(c::ExaCore, ::Tuple, ::Tuple, ::Tuple, ::Tuple) = c
@inline _concretize(c::ExaCore, var, par, obj, cons) = _with_blocks(
    c, _materialize(var), _materialize(par), _materialize(obj), _materialize(cons),
    _materialize_refs(c.refs),
)
# The core with its block storage replaced, built positionally: the keyword copy
# `ExaCore(c; var = ...)` cannot be inferred here (its keywords come from splatting the
# fields), and its keyword body then compiles default-argument code for an abstract
# backend that packages loaded later can invalidate.
@inline _with_blocks(c::ExaCore{T}, var, par, obj, cons, refs) where {T} = ExaCore{T}(
    c.name, c.backend, var, par, obj, cons, c.subexprs,
    c.nvar, c.npar, c.ncon, c.nconaug, c.nobj, c.nnzc, c.nnzg, c.nnzj, c.nnzh,
    c.x0, c.θ, c.lvar, c.uvar, c.y0, c.lcon, c.ucon,
    c.minimize, c.tag, refs, c.oracles, c.scalar_oracles, c.evals, c.nargs,
)

@inline _exa_core_from_x0(x0, backend; kwargs...) =
    _exa_core(eltype(x0); x0, backend, kwargs...)
@inline ExaCore(c::C; kwargs...) where {T, C <: ExaCore{T}} = _exa_core(
    T;
    zip(fieldnames(C), ntuple(i -> getfield(c, i), Val(fieldcount(C))))...,
    kwargs...,
)
@inline default_T(backend) = Float64

# ── Instantiating a core built against `arg` ─────────────────────────────────
#
# Every field is passed through `instantiate`, which is the identity on anything
# with no argument dependency — so a core built without `arg` is rebuilt from
# its own fields and is indistinguishable from itself.  `T` is carried across
# rather than re-derived: it is the float type the core was created with, and
# instantiating changes sizes, never the element type.

# `Vararg{Any,N}`: see the note on the `Tuple` method in argument.jl — forces
# specialization so the field-by-field mapping stays static under `--trim`.
function instantiate(c::ExaCore{T}, a::Vararg{Any, N}) where {T, N}
    return ExaCore{T}(
        c.name,
        c.backend,
        instantiate(c.var, a...),
        instantiate(c.par, a...),
        _iters_to_backend(instantiate(c.obj, a...), c.backend),
        _iters_to_backend(instantiate(c.cons, a...), c.backend),
        instantiate(c.subexprs, a...),
        instantiate(c.nvar, a...),
        instantiate(c.npar, a...),
        instantiate(c.ncon, a...),
        instantiate(c.nconaug, a...),
        instantiate(c.nobj, a...),
        instantiate(c.nnzc, a...),
        instantiate(c.nnzg, a...),
        instantiate(c.nnzj, a...),
        instantiate(c.nnzh, a...),
        instantiate(c.x0, a...),
        instantiate(c.θ, a...),
        instantiate(c.lvar, a...),
        instantiate(c.uvar, a...),
        instantiate(c.y0, a...),
        instantiate(c.lcon, a...),
        instantiate(c.ucon, a...),
        c.minimize,
        instantiate(c.tag, a...),
        instantiate(c.refs, a...),
        instantiate(c.oracles, a...),
        instantiate(c.scalar_oracles, a...),
        instantiate(c.evals, a...),
        Val(0),
    )
end

# An iterator built from an argument node (`ArgNode1(f, N)` and the like) is
# computed by `instantiate` on the host. `add_con`/`add_obj` move iterators to
# the core's backend when a block is added; a recipe core's iterators only
# exist after instantiation, so they are moved here. A merged family keeps its
# lazy iterator (see merge.jl): device finalization builds its layout.
@inline _iters_to_backend(blocks, ::Nothing) = blocks
# at add time a deferred iterator (`for d in arg.data`) has nothing to move
# yet: it is moved here, once instantiated (a backend's `convert_array` may
# broadcast over it, which a placeholder refuses, as Metal's does)
@inline _add_time_iter(pars, backend) = convert_array(pars, backend)
@inline _add_time_iter(pars::AbstractArgNode, backend) = pars
@inline _iters_to_backend(blocks, backend) = map(b -> _iter_to_backend(b, backend), blocks)
@inline _iter_to_backend(b, backend) = b
@inline _iter_to_backend(b::Objective, backend) = Objective(b.f, convert_array(b.itr, backend))
@inline _iter_to_backend(b::Constraint, backend) =
    Constraint(b.f, convert_array(b.itr, backend), b.offset, b.size, b.tag)
@inline _iter_to_backend(b::ConstraintAugmentation, backend) =
    ConstraintAugmentation(b.f, convert_array(b.itr, backend), b.oa, b.dims, b.tag)

instantiate(v::Variable, a::Vararg{Any, N}) where {N} =
    Variable(
    instantiate(v.size, a...), instantiate(v.length, a...), instantiate(v.offset, a...),
    v.name, instantiate(v.tag, a...)
)
instantiate(p::Parameter, a::Vararg{Any, N}) where {N} =
    Parameter(
    instantiate(p.size, a...), instantiate(p.length, a...), instantiate(p.offset, a...),
    instantiate(p.tag, a...)
)
instantiate(e::Expression, a::Vararg{Any, N}) where {N} =
    Expression(
    instantiate(e.size, a...), instantiate(e.length, a...), instantiate(e.f, a...),
    instantiate(e.iter, a...), instantiate(e.tag, a...)
)
instantiate(o::Objective, a::Vararg{Any, N}) where {N} = Objective(instantiate(o.f, a...), instantiate(o.itr, a...))
instantiate(c::Constraint, a::Vararg{Any, N}) where {N} =
    Constraint(
    instantiate(c.f, a...), instantiate(c.itr, a...), instantiate(c.offset, a...),
    instantiate(c.size, a...), instantiate(c.tag, a...)
)
instantiate(c::ConstraintAugmentation, a::Vararg{Any, N}) where {N} =
    ConstraintAugmentation(
    instantiate(c.f, a...), instantiate(c.itr, a...),
    instantiate(c.oa, a...), instantiate(c.dims, a...),
    instantiate(c.tag, a...)
)
instantiate(f::SIMDFunction, a::Vararg{Any, N}) where {N} =
    SIMDFunction(
    instantiate(f.f, a...), f.comp1, f.comp2,
    instantiate(f.o0, a...), instantiate(f.o1, a...), instantiate(f.o2, a...),
    f.o1step, f.o2step
)

# `instantiate` is the identity on anything it has no method for, which is what
# makes it safe to apply everywhere — and also means a type it does not know how
# to walk would pass through with its argument nodes intact, producing a model
# that looks built and is not.  This turns that silent case into a loud one: it
# asks the *type* of the instantiated core whether `AbstractArgNode` still
# appears anywhere inside it.
#
# The check itself walks types with `fieldtypes` / `IdSet`, which is fine at
# model-build time and is not something `juliac --trim=safe` can compile.  It is
# therefore selected by dispatch on a `Val`, so `check = Val(false)` makes it
# provably unreachable and trimmable rather than merely skipped at runtime.
@inline _assert_instantiated(::Val{false}, c) = c
function _assert_instantiated(::Val{true}, c)
    if _mentions_arg(typeof(c))
        throw(
            ArgumentError(
                "instantiating this core left argument placeholders in it " *
                    "($(typeof(c))). Some field type has no `instantiate` method — " *
                    "add one rather than relying on the identity fallback.",
            ),
        )
    end
    return c
end

function _mentions_arg(@nospecialize(T), seen = Base.IdSet{Any}())
    T isa Type || return false
    T in seen && return false
    push!(seen, T)
    T <: AbstractArgNode && return true
    U = Base.unwrap_unionall(T)
    U isa DataType || return false
    for p in U.parameters
        _mentions_arg(p, seen) && return true
    end
    isconcretetype(U) || return false
    for ft in fieldtypes(U)
        _mentions_arg(ft, seen) && return true
    end
    return false
end


Base.show(io::IO, c::ExaCore{T, VT, B}) where {T, VT, B} = print(
    io,
    """
    An ExaCore

      Float type: ...................... $T
      Array type: ...................... $VT
      Backend: ......................... $B

      number of objective patterns: .... $(length(c.obj))
      number of constraint patterns: ... $(length(c.cons))
    """,
)

"""
    AbstractExaModel

An abstract type for ExaModel, which is a subtype of `NLPModels.AbstractNLPModel`.
"""
abstract type AbstractExaModel{T, VT, E} <: NLPModels.AbstractNLPModel{T, VT} end

struct ExaModel{T, VT, E, V, P, O, C, S, R, SE, SJ, SH, SK} <: AbstractExaModel{T, VT, E}
    name::Symbol
    vars::V
    pars::P
    objs::O
    cons::C
    subexprs::SE               # Tuple of stages (SubexprStage / SubexprSumStage), newest first
    abuf::VT                   # adjoint buffer for buffered subexpressions (θ-length)
    sjac::SJ                   # SubexprJac (Jacobian elimination maps) or nothing
    shess::SH                  # SubexprHess (Hessian elimination maps) or nothing
    ska::SK                    # device (KA) buffered-evaluation artifact or nothing
    θ::VT
    meta::NLPModels.NLPModelMeta{T, VT}
    counters::NLPModels.Counters
    ext::E
    tag::S
    refs::R
end

function Base.show(io::IO, c::AbstractExaModel{T, VT}) where {T, VT}
    println(io, "An ExaModel{$T, $VT, ...}\n")
    return Base.show(io, c.meta)
end

"""
    ExaModel(core; prod = false, precompile = false, variable_bounds_analysis = true, constraint_bounds_analysis = true)

Returns an `ExaModel` object, which can be solved by nonlinear
optimization solvers within `JuliaSmoothOptimizer` ecosystem, such as
`NLPModelsIpopt` or `MadNLP`.

With `precompile = true`, the callbacks are compiled before the model is returned, so that the
first call a solver or a benchmark makes spends no time compiling. On the CPU nothing is
evaluated. On a device kernels compile only when they launch, so each callback is evaluated
once at the starting point (see [`precompile_callbacks`](@ref)).

`variable_bounds_analysis` and `constraint_bounds_analysis` are passed to
`NLPModels.NLPModelMeta`. When `true` (the default), the model's meta holds the index sets
`ifix`, `ilow`, `iupp`, `irng`, `ifree`, `iinf` (variables) and `jfix`, `jlow`, `jupp`,
`jrng`, `jfree`, `jinf` (constraints). Setting them to `false` skips computing these sets,
which avoids the `findall` calls on device arrays when the model lives on a GPU. Leave them
`true` if anything reads those sets: `NLPModelsModifiers.SlackModel`, for example, reads
`jlow`, `jupp` and `jrng` directly, and `show` reports their sizes. With
`constraint_bounds_analysis = false`, NLPModels answers `equality_constrained`,
`inequality_constrained` and `has_equalities` by iterating over `lcon` and `ucon` element by
element, which fails on a GPU array when scalar indexing is disallowed.

## Example
```jldoctest
julia> using ExaModels

julia> c = ExaCore();                           # create an ExaCore object

julia> c, x = add_var(c, 1:10);               # create variables

julia> c, _ = add_obj(c, x[i]^2 for i in 1:10); # set objective function

julia> m = ExaModel(c)                          # create an ExaModel object
An ExaModel{Float64, Vector{Float64}, ...}

  Problem name: Generic
   All variables: ████████████████████ 10     All constraints: ⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅ 0
            free: ████████████████████ 10                free: ⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅ 0
           lower: ⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅ 0                lower: ⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅ 0
           upper: ⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅ 0                upper: ⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅ 0
         low/upp: ⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅ 0              low/upp: ⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅ 0
           fixed: ⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅ 0                fixed: ⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅ 0
          infeas: ⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅ 0               infeas: ⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅ 0
            nnzh: ( 81.82% sparsity)   10              linear: ⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅ 0
                                                    nonlinear: ⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅⋅ 0
                                                         nnzj: (------% sparsity)
                                                     lin_nnzj: (------% sparsity)
                                                     nln_nnzj: (------% sparsity)

julia> using NLPModelsIpopt

julia> result = ipopt(m; print_level=0)    # solve the problem
"Execution stats: first-order stationary"

```
"""
# No-oracle path: always returns ExaModel (type-stable for juliac --trim=safe).
function ExaModel(
        c::ExaCore{T, VT, B, S, V, P, O, C, R, Tuple{}, Tuple{}, Tuple{}};
        prod = false,
        precompile = false,
        variable_bounds_analysis::Bool = true,
        constraint_bounds_analysis::Bool = true,
        kwargs...,
    ) where {T, VT, B, S, V, P, O, C, R}
    _recipe_check(c)
    m = _build_model(
        c, c.var, c.par, c.obj, c.cons, prod;
        variable_bounds_analysis, constraint_bounds_analysis,
    )
    precompile && _compile_callbacks(m, prod)
    return m
end

# A tuple-storage core is already concrete: build directly, which keeps this path
# inferable for `juliac --trim=safe`. For `Vector{Any}` storage, `_concretize` is not
# inferable, so build behind `invokelatest`: `_model_from_core` is then compiled for the
# concrete core only, and nothing here has a backedge to an abstractly inferred copy
# that packages loaded later could invalidate.
_build_model(c, ::Tuple, ::Tuple, ::Tuple, ::Tuple, prod; kwargs...) =
    _model_from_core(c, prod; kwargs...)
_build_model(c, var, par, obj, cons, prod; kwargs...) =
    Base.invokelatest(_model_from_dynamic_core, c, prod; kwargs...)
_model_from_dynamic_core(c, prod; kwargs...) =
    Base.invokelatest(_model_from_core, Base.invokelatest(_concretize, c), prod; kwargs...)

function _model_from_core(
        c::ExaCore{T},
        prod;
        variable_bounds_analysis::Bool = true,
        constraint_bounds_analysis::Bool = true,
    ) where {T}
    c = _finalize_merged(c)
    prod && !isempty(c.subexprs) && error(
        "ExaModel(c; prod = true) is not yet supported with buffered subexpressions",
    )
    sjac, resolved, localrows = _build_subexpr_jac(T, c.subexprs, c.cons, c.nnzj)
    shess = _build_subexpr_hess(T, c.subexprs, c.obj, c.cons, c.nnzh, localrows, resolved, length(c.θ))
    ska = build_subexpr_ka(c, sjac, shess, c.nvar, localrows)
    return ExaModel(
        c.name,
        c.var,
        c.par,
        c.obj,
        c.cons,
        c.subexprs,
        _make_abuf(c.subexprs, c.θ),
        sjac,
        shess,
        ska,
        # A model owns its parameter storage: `instantiate` passes a container
        # with no placeholder in it through by identity, so without this copy
        # every model built from one core — including every instance of a
        # compiled recipe — would share one θ, and setting a parameter on one
        # would set it on all.
        copy(c.θ),
        NLPModels.NLPModelMeta(
            c.nvar;
            variable_bounds_analysis,
            constraint_bounds_analysis,
            ncon = c.ncon,
            nnzj = sjac === nothing ? c.nnzj : length(sjac.rows),
            nnzh = shess === nothing ? c.nnzh : length(shess.rows),
            x0 = (c.x0),
            lvar = (c.lvar),
            uvar = (c.uvar),
            y0 = (c.y0),
            lcon = (c.lcon),
            ucon = (c.ucon),
            minimize = c.minimize,
        ),
        NLPModels.Counters(),
        build_extension(c; prod),
        c.tag,
        c.refs,
    )
end

# Oracle path: always returns ExaModelWithOracle (type-stable for juliac --trim=safe).
function ExaModel(c::ExaCore; prod = false, precompile = false, kwargs...)
    _recipe_check(c)
    m = _build_oracle_model(c, c.var, c.par, c.obj, c.cons; prod, kwargs...)
    precompile && _compile_callbacks(m, prod)
    return m
end

# As `_build_model`: direct for tuple storage, behind `invokelatest` for `Vector{Any}`.
_build_oracle_model(c, ::Tuple, ::Tuple, ::Tuple, ::Tuple; kwargs...) =
    _oracle_model_from_core(c; kwargs...)
_build_oracle_model(c, var, par, obj, cons; kwargs...) =
    Base.invokelatest(_build_dynamic_oracle_model, c; kwargs...)
_build_dynamic_oracle_model(c; kwargs...) =
    Base.invokelatest(_oracle_model_from_core, Base.invokelatest(_concretize, c); kwargs...)

function _oracle_model_from_core(c::ExaCore; kwargs...)
    cc = _finalize_merged(c)
    isempty(cc.subexprs) ||
        error("buffered subexpressions are not supported together with oracles yet")
    return _build_with_oracle(cc; kwargs...)
end

"""
    ExaModel(core, argvals; kwargs...)

Instantiate a `core` that was built against [`ArgSource`](@ref) placeholders, then
build the model from it.  One `argvals` is supplied per placeholder the core
was built with, in the order [`ExaCore`](@ref) returned them.

`argvals = nothing` (the default) is the ordinary path and does nothing at all:
a core with no argument dependency is built exactly as before.

## Example
```jldoctest
julia> using ExaModels

julia> c, N, v = ExaCore(nargs = Val(2));

julia> @add_var(c, x, N; start = v);

julia> m = ExaModel(c, 3, [1.0, 2.0, 3.0]);

julia> m.meta.nvar, m.meta.x0
(3, [1.0, 2.0, 3.0])
```
"""
# Concretized before `instantiate`: the walk relies on block types, and
# `_assert_instantiated` on the *core's* type — `Vector{Any}` storage would
# hide leftover placeholders from both.
function ExaModel(c::ExaCore, a, as...; check = Val(true), kwargs...)
    _arity_check(c.nargs, Val(length(as) + 1))
    return _instantiated_model(c, c.var, c.par, c.obj, c.cons, check, (a, as...); kwargs...)
end

# As `_build_model`: direct for tuple storage, behind `invokelatest` for `Vector{Any}`,
# whose instantiated core is not inferable.
_instantiated_model(c, ::Tuple, ::Tuple, ::Tuple, ::Tuple, check, args; kwargs...) =
    ExaModel(_assert_instantiated(check, instantiate(c, args...)); kwargs...)
_instantiated_model(c, var, par, obj, cons, check, args; kwargs...) =
    Base.invokelatest(_instantiated_model_dynamic, c, check, args; kwargs...)
# Each stage is called through `invokelatest` on the concrete value the previous one
# returned, so no part of this is inferred for an abstract core.
function _instantiated_model_dynamic(c, check, args; kwargs...)
    cc = Base.invokelatest(_concretize, c)
    ic = Base.invokelatest(instantiate, cc, args...)
    return Base.invokelatest(_instantiated_model_finish, check, ic; kwargs...)
end
_instantiated_model_finish(check, ic; kwargs...) =
    ExaModel(_assert_instantiated(check, ic); kwargs...)

# One value per placeholder, checked against the arity the core recorded. Both
# `Val`s are known statically, so a correct call compiles to nothing at all.
#
# Worth doing rather than leaving to the machinery: too FEW values reached
# `instantiate(::ArgSource{K}, a...) = a[K]` and surfaced as a `BoundsError`
# from somewhere inside the build, and too MANY were accepted in silence,
# because nothing consumes the surplus. Arguments being positional, a
# transposition is the mistake to expect, and one that adds an argument would
# have built a different model without a word.
#
# `Val{0}` means the core did not DECLARE an arity — not that it has no
# placeholders. `ArgSource()` is public and documented, so the stated use case
# writes `arg.N` into a plain `ExaCore()`, which records `Val(0)` and is still a
# genuine recipe. An undeclared core therefore keeps the old behaviour: build
# it, and let `_assert_instantiated` judge the result. Only a core that said how
# many values it wants is held to it.
@inline _arity_check(::Val{0}, ::Val) = nothing
@inline _arity_check(::Val{0}, ::Val{0}) = nothing     # not the ambiguity
@inline _arity_check(::Val{N}, ::Val{N}) where {N} = nothing
_arity_check(::Val{N}, ::Val{M}) where {N, M} = throw(
    ArgumentError(
        "this core was built against $N placeholder$(N == 1 ? "" : "s") but " *
            "$M value$(M == 1 ? " was" : "s were") given. Supply one per " *
            "placeholder, in the order `ExaCore` returned them.",
    ),
)
ExaModel(c::ExaCore, ::Nothing; kwargs...) = ExaModel(c; kwargs...)

# A core built against `ArgSource` placeholders is not a model yet.  Reaching
# `NLPModelMeta` with a deferred `nvar` fails with a `MethodError` naming a
# nested node type, which says nothing about the actual mistake.  The check is
# by dispatch on a `Val`, so it costs an ordinary core nothing.
# The core records its own arity, so this is a dispatch on a type parameter
# rather than a scan over ten field values — and `Val(0)` resolves to a method
# that does nothing, which is what an ordinary core pays.
# Same asymmetry: a declared arity answers by dispatch, and an undeclared core
# falls back to scanning the slots a placeholder would have to reach. The scan
# is resolved by `_anyarg`'s method table, so it is compile-time either way —
# what the declaration buys is a definite answer where the scan can only see
# what is directly in a field.
@inline _reject_recipe(::Val{0}, c) = _reject_undeclared(
    _anyarg(c.nvar, c.ncon, c.npar, c.x0, c.θ, c.lvar, c.uvar, c.y0, c.lcon, c.ucon),
)
_reject_recipe(::Val{N}, c) where {N} = throw(
    ArgumentError(
        "this core was built against $N `ArgSource` placeholder$(N == 1 ? "" : "s"), " *
            "so it is a recipe rather than a model — supply one value per " *
            "placeholder, in the order `ExaCore` returned them: `ExaModel(core, 1000)`.",
    ),
)
@inline _reject_undeclared(::Val{false}) = nothing
_reject_undeclared(::Val{true}) = throw(
    ArgumentError(
        "this core was built against `ArgSource` placeholders, so it is a " *
            "recipe rather than a model — supply one value per placeholder, in " *
            "the order `ExaCore` returned them: `ExaModel(core, 1000)`.",
    ),
)
@inline _recipe_check(c) = _reject_recipe(c.nargs, c)

build_extension(c::ExaCore; kwargs...) = nothing

@inline function Base.getindex(v::V, i) where {V <: AbstractVariable}
    _bound_check(v.size, i)
    return _indexed_var(i, v.offset - _start(v.size[1]) + 1)
end
# For symbolic (AbstractNode) indices: use Node2 directly so the offset (runtime Int)
# is stored as a plain Int64 child — giving concrete type Node2{+, I, Int64}.
# Going through _add_node_real would wrap the runtime offset in Val(d2::Int64),
# which is type-unstable and breaks juliac --trim=safe.
@inline _indexed_var(i::I, o::Int) where {I <: AbstractNode} = Var(Node2(+, i, o))
# A deferred offset enters the graph the same way any argument scalar does, so
# that a graph carrying one is still evaluable (it answers the sparsity probe)
# rather than a shape nothing can walk.
@inline _indexed_var(i::I, o::AbstractArgNode) where {I <: AbstractNode} =
    Var(Node2(+, i, ArgLeaf(o)))

# A symbolic *index* — `x[n]` with `n = arg.N`, which the boundary cases of the
# LuksanVlcek problems are written with.  Index and offset are folded together
# in the argument world and enter as a single leaf, so instantiation yields
# `Var{Int}`: byte-identical to what a concrete build produces, rather than a
# `Var` wrapping an arithmetic node that would be re-evaluated per row.
@inline _indexed_var(i::AbstractArgNode, o) = Var(ArgLeaf(i + o))
@inline _indexed_var(i, o) = Var(i + o)
@inline function _getindex(v::V, is, ::Val{false}) where {V <: AbstractVariable}
    @assert(length(is) == length(v.size), "Variable index dimension error")
    _bound_check(v.size, is)
    return Var(_lin_index(v.offset, is, _start.(v.size), _length.(v.size)))
end

# Expression indexing - evaluates the expression directly
# For concrete indices, look up the iterator element and apply f
# For symbolic indices (during expression building), create symbolic iterator elements
@inline function Base.getindex(s::Expression, i::I) where {I <: Integer}
    _bound_check(s.size, i)
    idx = i - _start(s.size[1]) + 1
    return _reindex(s.f, s.iter[idx])
end
@inline function Base.getindex(s::Expression, i)
    # Symbolic index case - the symbolic index IS the iterator element
    # No adjustment needed; the index is used directly in expression building
    _check_positional(s)
    return _reindex(s.f, i)
end
@inline function Base.getindex(s::Expression, is::Vararg{I, N}) where {I <: Integer, N}
    @assert(length(is) == length(s.size), "Expression index dimension error")
    _bound_check(s.size, is)
    idx = idxx(is .- (_start.(s.size) .- 1), _length.(s.size))
    return _reindex(s.f, s.iter[idx])
end
@inline function _getindex(s::Expression, is, ::Val{false})
    # Symbolic indices case - the symbolic indices ARE the iterator elements
    # No adjustment needed; the indices are used directly in expression building
    @assert(length(is) == length(s.size), "Expression index dimension error")
    _check_positional(s)
    return _reindex(s.f, is)
end

# A symbolic index is used in place of the iterator element, which is right only
# when the element at index `k` is `k` itself, counting each axis from where
# integer indexing counts it.
@inline _check_positional(s::Expression) = _positional(s.size, s.iter) || throw(
    ArgumentError(
        "a symbolic index into this expression would be used in place of its " *
            "iterator's element, but the element at index k is not k. Iterate the " *
            "elements in the generator instead, as in `(x[p_i] for (i, p_i) in zip(1:n, p))`, " *
            "or build the expression with `buffered = true`.",
    ),
)
# Unit ranges and their products, and a recipe's placeholder range (`1:arg.N`, whose
# axis is `length(collect(1:arg.N))`), are positional. Any other placeholder iterator
# has no elements until instantiation, so it is refused; an array is checked.
_positional(ns, iter) =
    ns isa Tuple{Vararg{Union{UnitRange, ArgNode1{typeof(length), <:ArgNode1{typeof(collect), <:ArgNode2{Colon}}}}}} ||
    _positional_iter(ns, iter)
_positional_iter(ns, iter) = false
function _positional_iter(ns, iter::AbstractArray)
    starts = map(n -> n isa UnitRange ? first(n) : 1, ns)
    for I in CartesianIndices(iter)
        k = Tuple(I) .+ (starts .- 1)
        iter[I] == (length(k) == 1 ? k[1] : k) || return false
    end
    return true
end

# BufferedExpression indexing - resolves to the θ slot holding the element's
# buffered value instead of splicing the subexpression tree into the use site.
# Like Var indexing (see _indexed_var), a symbolic index keeps the runtime
# offset as a plain Int child of Node2 for type stability under juliac.
@inline _subexpr_slot(i::I, o::Int) where {I <: AbstractNode} = SubexprNode(Node2(+, i, o))
@inline _subexpr_slot(i, o) = SubexprNode(i + o)

@inline function Base.getindex(s::BufferedExpression, i::I) where {I <: Integer}
    _bound_check(s.size, i)
    return SubexprNode(s.offset + i - _start(s.size[1]) + 1)
end
@inline function Base.getindex(s::BufferedExpression, i)
    # Symbolic index case - slot = offset + (i - start + 1)
    return _subexpr_slot(i, s.offset - _start(s.size[1]) + 1)
end
@inline function Base.getindex(s::BufferedExpression, is::Vararg{I, N}) where {I <: Integer, N}
    @assert(length(is) == length(s.size), "Expression index dimension error")
    _bound_check(s.size, is)
    return SubexprNode(s.offset + idxx(is .- (_start.(s.size) .- 1), _length.(s.size)))
end
# the non-colon branch of the `_Indexable` router (`s[:, k]` goes through
# `_getindex(x, is, ::Val{true})`, like the other indexables)
@inline function _getindex(s::BufferedExpression, is, ::Val{false})
    @assert(length(is) == length(s.size), "Expression index dimension error")
    return _subexpr_slot(idxx(is .- (_start.(s.size) .- 1), _length.(s.size)), s.offset)
end

@inline function Base.getindex(p::P, i) where {P <: Parameter}
    _bound_check(p.size, i)
    return ParameterNode(i + (p.offset - _start(p.size[1]) + 1))
end
@inline function _getindex(p::P, is, ::Val{false}) where {P <: Parameter}
    @assert(length(is) == length(p.size), "Parameter index dimension error")
    _bound_check(p.size, is)
    return ParameterNode(_lin_index(p.offset, is, _start.(p.size), _length.(p.size)))
end

# `x[:, i]` expands each colon axis to its entries, column-major as in Base.
const _Indexable = Union{AbstractVariable, Expression, BufferedExpression, Parameter}
@inline Base.getindex(x::_Indexable, is...) = _getindex(x, is, _hascolon(is))
@inline Base.getindex(v::V, ::Colon) where {V <: AbstractVariable} = _allentries(v)
@inline Base.getindex(s::Expression, ::Colon) = _allentries(s)
@inline Base.getindex(s::BufferedExpression, ::Colon) = _allentries(s)
@inline Base.getindex(p::P, ::Colon) where {P <: Parameter} = _allentries(p)
@inline _allentries(x) = _getindex(x, map(_ -> :, x.size), Val(true))

@inline _hascolon(::Tuple{}) = Val(false)
@inline _hascolon(::Tuple{Colon, Vararg{Any}}) = Val(true)
@inline _hascolon(is::Tuple) = _hascolon(Base.tail(is))

@inline _axis(n, ::Colon) = _start(n):(_start(n) + _length(n) - 1)
@inline _axis(n, i) = (i,)
@inline function _getindex(x, is, ::Val{true})
    @assert(length(is) == length(x.size), "Colon index dimension error")
    return Tuple(x[I...] for I in Iterators.product(map(_axis, x.size, is)...))
end


function _bound_check(sizes, i::I) where {I <: Integer}
    return __bound_check(sizes[1], i)
end
function _bound_check(sizes, is::NTuple{N, I}) where {I <: Integer, N}
    __bound_check(sizes[1], is[1])
    return _bound_check(sizes[2:end], is[2:end])
end
_bound_check(sizes, is) = nothing
_bound_check(sizes, is::Tuple{}) = nothing

# A symbolic extent cannot be checked until it is instantiated; the check that
# matters then happens on the instantiated core.  Likewise a symbolic index:
# neither side is known here.
function __bound_check(a::AbstractArgNode, b)
    return nothing
end
function __bound_check(a, b::AbstractArgNode)
    return nothing
end
function __bound_check(a::AbstractArgNode, b::AbstractArgNode)
    return nothing
end
function _bound_check(sizes, i::AbstractArgNode)
    return nothing
end
function __bound_check(a::I, b::I) where {I <: Integer}
    return @assert(1 <= b <= a, "Variable index bound error")
end
function __bound_check(a::UnitRange{Int}, b::I) where {I <: Integer}
    return @assert(b in a, "Variable index bound error")
end


function append!(backend, a, b::Base.Generator, lb)
    if lb != 0
        b = _adapt_gen(b)
        la = length(a)
        resize!(a, la + lb)
        map!(convert_function(b.f, backend), view(a, (la + 1):(la + lb)), convert_array(b.iter, backend))
    end
    return a
end

function append!(backend, a, b::Base.Generator{UnitRange{I}}, lb) where {I}
    if lb != 0
        la = length(a)
        resize!(a, la + lb)
        map!(convert_function(b.f, backend), view(a, (la + 1):(la + lb)), b.iter)
    end
    return a
end

function append!(backend, a, b::AbstractArray, lb)
    if lb != 0
        la = length(a)
        resize!(a, la + lb)
        map!(identity, view(a, (la + 1):(la + lb)), convert_array(b, backend))
    end
    return a
end

function append!(backend, a, b::Number, lb)
    if lb != 0
        la = length(a)
        resize!(a, la + lb)
        fill!(view(a, (la + 1):(la + lb)), eltype(a)(b))
    end
    return a
end

@inline total(ns) = _total(ns...)
@inline _total() = 1
@inline _total(n, ns...) = _length(n) * _total(ns...)
@inline _length(n::Integer) = Int(n)
# Every other axis is measured by its LENGTH, whatever iterates it: a range,
# a collection of data points (`for (i, tau) in nodes` — catmix's collocation
# table), a zipped pair (`for (i, v) in zip(2:4, angles)` — steering's
# boundary conditions). A number is the count itself (above), and a symbolic
# node defers (below); everything else answers `length`. Enumerating iterator
# types here was the losing game: each new model brought the next one, each
# time as a swallowed status 2 in a compiled library's layout query.
@inline _length(n) = length(n)
@inline size(ns) = _size(ns...)
@inline _size() = ()
@inline _size(n, ns...) = (_length(n), _size(ns...)...)
@inline _start(n::Int) = 1
@inline _start(n::UnitRange) = n.start

# A symbolic dimension defers to itself: at instantiation the node resolves to
# an `Int` or a `UnitRange` and the methods above then apply unchanged, so
# `arg.N` and `1:arg.N` (the range needs ExaModelsCompiler) need no separate
# handling here.
@inline _length(n::AbstractArgNode) = ArgCall(_length, (n,))
@inline _start(n::AbstractArgNode) = ArgCall(_start, (n,))

# A generator is arg-dependent when the thing it iterates is; look through it
# rather than at it.
@inline _anyarg(g::Base.Generator, xs...) = _anyarg(g.iter, xs...)

# `start = (f(i) for i in 1:arg.N)` — the body is untouched (it runs per element
# once the iterator is concrete); only what it iterates is deferred.
@inline instantiate(g::Base.Generator, a::Vararg{Any, N}) where {N} = Base.Generator(g.f, instantiate(g.iter, a...))

# A product iterator is arg-dependent when any of the ranges it crosses is.
@inline _anyarg(p::Base.Iterators.ProductIterator, xs...) = _anyarg(p.iterators..., xs...)
@inline instantiate(p::Base.Iterators.ProductIterator, a::Vararg{Any, N}) where {N} =
    Base.Iterators.product(instantiate(p.iterators, a...)...)

# `append!` mutates its accumulator and returns it.  That is exactly right while
# the core is being built eagerly, and wrong once the append has to wait for an
# argument: instantiation must be repeatable and must not write into the
# concrete prefix captured at build time.  So the deferred form copies first.
@inline _append_slot(backend, a, b, lb) = _append_slot(_anyarg(a, b, lb), backend, a, b, lb)
@inline _append_slot(::Val{false}, backend, a, b, lb) = append!(backend, a, b, lb)
@inline _append_slot(::Val{true}, backend, a, b, lb) =
    ArgCall(_append_copy, (backend, a, b, lb))
@inline _append_copy(backend, a, b, lb) = append!(backend, copy(a), b, lb)

"""
    add_var(core, dims...; start = 0, lvar = -Inf, uvar = Inf, name = nothing, tag = nothing)

Adds variables with dimensions specified by `dims` to `core`. `dims` can be either `Integer` or `UnitRange`. Returns `(core, Variable)`.

## Keyword Arguments
- `start`: The initial guess of the solution. Can either be `Number`, `AbstractArray`, or `Generator`.
- `lvar` : The variable lower bound. Can either be `Number`, `AbstractArray`, or `Generator`.
- `uvar` : The variable upper bound. Can either be `Number`, `AbstractArray`, or `Generator`.
- `name` : When given as `Val(:name)`, registers the variable in `core` for later retrieval as `core.name` or `model.name`. See [`@add_var`](@ref) for the idiomatic named interface.
- `tag`  : User-defined metadata attached to the variable block (e.g., scenario identifier for two-stage models).

## Example
```jldoctest
julia> using ExaModels

julia> c = ExaCore();

julia> c, x = add_var(c, 10; start = (sin(i) for i=1:10));

julia> x
Variable

  x ∈ R^{10}

julia> c, y = add_var(c, 2:10, 3:5; lvar = zeros(9,3), uvar = ones(9,3));

julia> y
Variable

  x ∈ R^{9 × 3}

```
"""
@inline function add_var(
        c::C,
        ns...;
        tag = nothing,
        name = nothing,
        start = zero(T),
        lvar = T(-Inf),
        uvar = T(Inf),
    ) where {T, C <: ExaCore{T}}
    return _add_var(c, tag, name, start, lvar, uvar, ns...)
end

@inline function _add_var(c, tag, name, start, lvar, uvar, ns...)
    o = c.nvar
    len = total(ns)
    nvar = c.nvar + len

    x0 = _append_slot(c.backend, c.x0, start, len)
    lvar = _append_slot(c.backend, c.lvar, lvar, len)
    uvar = _append_slot(c.backend, c.uvar, uvar, len)

    v = Variable(ns, len, o, _val_name(name), tag)

    return (ExaCore(c; var = _prep(c.var, v), nvar = nvar, x0 = x0, lvar = lvar, uvar = uvar, refs = add_refs(c.refs, name, v)), v)
end

@inline _val_name(::Val{N}) where {N} = N
@inline _val_name(::Nothing) = :x
@inline add_refs(refs, ::Nothing, var) = refs
@inline add_refs(refs, ::Val{N}, var) where {N} = (; refs..., N => var)
# Vector storage: copy (the previous core must stay valid, like `_prep`),
# replace-or-append so a repeated name overwrites, matching NamedTuple splat.
add_refs(refs::ErasedRefs, ::Val{N}, var) where {N} = ErasedRefs(add_refs(refs.v, Val(N), var))
add_refs(refs::Vector{Pair{Symbol, Any}}, ::Val{N}, @nospecialize(var)) where {N} = _add_ref(refs, N, var)
# compiled once: not specialized on the name or on the block
Base.@nospecializeinfer function _add_ref(refs::Vector{Pair{Symbol, Any}}, N::Symbol, @nospecialize(var))
    out = copy(refs)
    i = findfirst(p -> p.first === N, out)
    if i === nothing
        push!(out, Pair{Symbol, Any}(N, var))
    else
        out[i] = Pair{Symbol, Any}(N, var)
    end
    return out
end


"""
    add_par(core, dims...; value = 0, name = nothing, tag = nothing)
    add_par(core, value::AbstractArray; name = nothing, tag = nothing)

Adds parameters to `core` and returns `(core, Parameter)`.

The first form specifies dimensions with `dims` (each an `Integer` or
`UnitRange`) and initial values via the `value` keyword. The second form
is a convenience that uses `size(value)` as the dimensions.

## Keyword Arguments
- `value`: Initial parameter values. Can be a `Number`, `AbstractArray`, or `Generator`.
- `name` : When given as `Val(:name)`, registers the parameter in `core` for later retrieval as `core.name` or `model.name`. See [`@add_par`](@ref) for the idiomatic named interface.
- `tag`  : User-defined metadata attached to the parameter block.

## Example
```jldoctest
julia> using ExaModels

julia> c = ExaCore();

julia> c, θ = add_par(c, ones(10));

julia> θ
Parameter

  θ ∈ R^{10}
```
"""
@inline function add_par(c::C, value::AbstractArray; tag = nothing, name = nothing) where {T, C <: ExaCore{T}}
    return _add_par(c, tag, name, value, Base.size(value)...)
end

@inline function add_par(c::C, n::AbstractRange; tag = nothing, name = nothing, value = zero(T)) where {T, C <: ExaCore{T}}
    return _add_par(c, tag, name, value, n)
end

@inline function add_par(c::C, ns...; tag = nothing, name = nothing, value = zero(T)) where {T, C <: ExaCore{T}}
    return _add_par(c, tag, name, value, ns...)
end

@inline function _add_par(c, tag, name, start, ns...)
    o = c.npar
    len = total(ns)
    npar = c.npar + len
    θ = _append_slot(c.backend, c.θ, start, len)
    p = Parameter(ns, len, o, tag)
    return (ExaCore(c; par = _prep(c.par, p), θ = θ, npar = npar, refs = add_refs(c.refs, name, p)), p)
end

"""
    set_value!(core, param, values)

Updates the values of parameter block `param` in a core, the counterpart of the
`ExaModel` method.  Parameters are model state, so
this takes effect without rebuilding; the same spelling as the two-stage
[`set_value!`](@ref), which takes an additional scenario index.

## Example
```jldoctest
julia> using ExaModels

julia> c = ExaCore();

julia> c, p = add_par(c, ones(5));

julia> set_value!(c, p, ones(5))
```
"""
function set_value!(c::ExaCore, param::Parameter, values::AbstractArray)
    if length(values) != param.length
        throw(
            DimensionMismatch(
                "Parameter size mismatch: expected $(param.length) elements, got $(length(values))",
            ),
        )
    end

    start_idx = param.offset + 1
    end_idx = param.offset + param.length

    copyto!(@view(c.θ[start_idx:end_idx]), values)

    return nothing
end

"""
    get_value(core, param)

Returns a view of the values of parameter block `param` in a core — the reader paired
with [`set_value!`](@ref), and the single-stage form of the two-stage
`get_value(model, param, scen)`.

## Example
```jldoctest
julia> using ExaModels

julia> c = ExaCore();

julia> c, p = add_par(c, ones(5));

julia> get_value(c, p)
5-element view(::Vector{Float64}, 1:5) with eltype Float64:
 1.0
 1.0
 1.0
 1.0
 1.0
```
"""
function get_value(c::ExaCore, param::Parameter)
    return view(c.θ, (param.offset + 1):(param.offset + param.length))
end

"""
    get_value(model, param)

Return a view of all values for `param` in `model.θ`.

For second-stage parameters in a two-stage model, use
`get_value(model, param, scen)` to extract a single scenario's slice.
"""
function get_value(model::ExaModel, param::Parameter)
    return view(model.θ, (param.offset + 1):(param.offset + param.length))
end

"""
    set_value!(model, param, values)

Update all values for `param` in `model.θ` to `values`.
"""
function set_value!(model::ExaModel, param::Parameter, values)
    if length(values) != param.length
        throw(
            DimensionMismatch(
                "expected $(param.length) elements, got $(length(values))"
            )
        )
    end
    copyto!(view(model.θ, (param.offset + 1):(param.offset + param.length)), values)
    return nothing
end

@inline _var_range(v::Variable) = (v.offset + 1):(v.offset + v.length)
@inline _con_range(c::Constraint) = (c.offset + 1):(c.offset + total(c.size))

"""
    get_start(model, var::Variable)
    get_start(model, con::Constraint)

Return a view of the initial-point values (`x0` for variables, `y0` for constraints).
"""
get_start(model::ExaModel, v::Variable) = view(model.meta.x0, _var_range(v))
get_start(model::ExaModel, c::Constraint) = view(model.meta.y0, _con_range(c))

"""
    get_lvar(model, var::Variable)

Return a view of the lower bounds for `var`.
"""
get_lvar(model::ExaModel, v::Variable) = view(model.meta.lvar, _var_range(v))

"""
    get_uvar(model, var::Variable)

Return a view of the upper bounds for `var`.
"""
get_uvar(model::ExaModel, v::Variable) = view(model.meta.uvar, _var_range(v))

"""
    get_lcon(model, con::Constraint)

Return a view of the lower bounds for `con`.
"""
get_lcon(model::ExaModel, c::Constraint) = view(model.meta.lcon, _con_range(c))

"""
    get_ucon(model, con::Constraint)

Return a view of the upper bounds for `con`.
"""
get_ucon(model::ExaModel, c::Constraint) = view(model.meta.ucon, _con_range(c))

@inline function _check_len(got, expected, label)
    return got == expected || throw(DimensionMismatch("$label: expected $expected elements, got $got"))
end

"""
    set_start!(model, var::Variable, values)
    set_start!(model, con::Constraint, values)

Update the initial-point values in-place (`x0` for variables, `y0` for constraints).
"""
function set_start!(model::ExaModel, v::Variable, values)
    _check_len(length(values), v.length, "set_start!")
    return copyto!(view(model.meta.x0, _var_range(v)), values)
end
function set_start!(model::ExaModel, c::Constraint, values)
    n = total(c.size)
    _check_len(length(values), n, "set_start!")
    return copyto!(view(model.meta.y0, _con_range(c)), values)
end

"""
    set_lvar!(model, var::Variable, values)

Update the lower bounds for `var` in-place.
"""
function set_lvar!(model::ExaModel, v::Variable, values)
    _check_len(length(values), v.length, "set_lvar!")
    return copyto!(view(model.meta.lvar, _var_range(v)), values)
end

"""
    set_uvar!(model, var::Variable, values)

Update the upper bounds for `var` in-place.
"""
function set_uvar!(model::ExaModel, v::Variable, values)
    _check_len(length(values), v.length, "set_uvar!")
    return copyto!(view(model.meta.uvar, _var_range(v)), values)
end

"""
    set_lcon!(model, con::Constraint, values)

Update the lower bounds for `con` in-place.
"""
function set_lcon!(model::ExaModel, c::Constraint, values)
    n = total(c.size)
    _check_len(length(values), n, "set_lcon!")
    return copyto!(view(model.meta.lcon, _con_range(c)), values)
end

"""
    set_ucon!(model, con::Constraint, values)

Update the upper bounds for `con` in-place.
"""
function set_ucon!(model::ExaModel, c::Constraint, values)
    n = total(c.size)
    _check_len(length(values), n, "set_ucon!")
    return copyto!(view(model.meta.ucon, _con_range(c)), values)
end

"""
    add_var(core, gen::Base.Generator; kwargs...)

Create variables constrained to equal the expressions produced by `gen`.
Equivalent to creating `length(gen.iter)` variables with equality constraints
tying each to the corresponding generator expression.
Returns `(core, Variable)`.
"""
@inline function add_var(
        c::C,
        gen::Base.Generator;
        tag = nothing,
        name = nothing,
        start = zero(T),
        lvar = T(-Inf),
        uvar = T(Inf),
        kwargs...
    ) where {T, C <: ExaCore{T}}
    gen = _adapt_gen(gen)
    n = length(gen.iter)
    c, x = add_var(c, n; tag, name = name, start = start, lvar = lvar, uvar = uvar, kwargs...)
    # Pair local 1-based index with original parameter so x[j] uses 1:n
    # while gen.f(orig) sees the original iterator element.
    pars = collect(enumerate(gen.iter))
    c, _ = add_con(c, x[j] - gen.f(orig) for (j, orig) in pars)
    return (c, x)
end


"""
    add_obj(core::ExaCore, generator; name = nothing)

Adds objective terms specified by a `generator` to `core`, and returns `(core, Objective)`. The terms are summed.

## Keyword Arguments
- `name`: When given as `Val(:name)`, registers the objective in `core` for later retrieval as `core.name` or `model.name`. See [`@add_obj`](@ref) for the idiomatic named interface.

## Example
```julia
julia> using ExaModels

julia> c = ExaCore();

julia> c, x = add_var(c, 10);

julia> c, obj = add_obj(c, x[i]^2 for i=1:10);

julia> obj
Objective

  ∑_{i ∈ I} f(x,i)

  f(x,i) = x[i]^2

  where |I| = 10
```
"""
function add_obj(c::C, gen; name = nothing) where {T, C <: ExaCore{T}}
    gen = _adapt_gen(gen)
    f = _block_simdfunction(c.obj, T, gen.f(DataSource()), c.nobj, c.nnzg, c.nnzh)
    pars = gen.iter

    return _add_obj_route(c.obj, c, f, pars, name)
end

"""
    add_obj(core::ExaCore, expr [, pars]; name = nothing)

Low-level form of [`add_obj`](@ref) that accepts a pre-built `AbstractNode`
expression `expr` evaluated over `pars`, and returns `(core, Objective)`.

When `name` is given as `Val(:name)`, the objective is also accessible as
`core.name` or `model.name`.

Prefer the generator form (`add_obj(core, gen)`) for typical use; this form
is intended for code that builds expression trees programmatically.
"""
function add_obj(c::C, expr::N, pars = 1:1; name = nothing) where {T, C <: ExaCore{T}, N <: AbstractNode}
    f = _block_simdfunction(c.obj, T, expr, c.nobj, c.nnzg, c.nnzh)

    return _add_obj_route(c.obj, c, f, _adapt_iter(pars), name)
end

# as for constraints (see `_add_con_route`): specialized in concrete storage,
# compiled once in dynamic storage, one body
@inline _add_obj_route(::Tuple, c, f, pars, name) = _add_obj(c, f, pars, name)
@inline function _add_obj_route(::Vector{Any}, c, f, pars, name)
    core, h = _add_obj_dyn(c, f, pars, length(pars), name)
    return _same_core(_core_changes(c, pars), c, core), h
end
# The row count comes from the caller, which knows the iterator's type: `length` on an
# iterator of unknown type is a runtime call that a package image cannot hold for Base's
# own ranges on Julia 1.10.
Base.@nospecializeinfer _add_obj_dyn(
    c, @nospecialize(f), @nospecialize(pars), @nospecialize(nitr), @nospecialize(name),
) =
    @inline _add_obj_body(c, f, pars, nitr, name)
_add_obj(c, f, pars, name = nothing) = _add_obj_body(c, f, pars, length(pars), name)
@inline function _add_obj_body(c, f, pars, nitr, name)
    nobj = c.nobj + nitr
    obj = Objective(f, _add_time_iter(pars, c.backend))
    # merged into a family, the per-row gradient/Hessian nnz steps come back from
    # the merge (the merged tree's footprint is its own); otherwise stored plain
    m = _merge_obj_via(c.obj, c, f, pars)
    objs, s1, s2 = m === nothing ? (_prep(c.obj, obj), f.o1step, f.o2step) : m
    core = ExaCore(
        c; nobj = nobj, nnzg = c.nnzg + nitr * s1, nnzh = c.nnzh + nitr * s2,
        obj = objs, refs = add_refs(c.refs, name, obj)
    )
    return core, _user_handle(c.refs, obj)
end


"""
    add_con(core, generator; start = 0, lcon = 0, ucon = 0, name = nothing, tag = nothing)
    add_con(core, expr, pars; start = 0, lcon = 0, ucon = 0, name = nothing, tag = nothing)
    add_con(core, dims...; start = 0, lcon = 0, ucon = 0, name = nothing, tag = nothing)

Adds constraints to `core` and returns `(core, Constraint)`.

**Generator form**: pass a `generator` that yields one expression per constraint row. Can 
instead use the low-level `add_con(core, expr, pars; ...)` if you have already built an 
expression tree.

**Dims form**: pass integer or `UnitRange` dimensions to create empty constraints,
then use [`add_con!`](@ref) / [`@add_con!`](@ref) to accumulate terms afterwards.
`dims` can be a single integer (`add_con(c, 9)`), multiple integers
(`add_con(c, 3, 4)` for a 3×4 grid), or `AbstractUnitRange` values
(`add_con(c, 1:3, 2:5)`) — matching the convention used by [`add_var`](@ref).

## Keyword Arguments
- `start`: The initial guess of the dual solution. Can either be `Number`, `AbstractArray`, or `Generator`.
- `lcon` : The constraint lower bound. Can either be `Number`, `AbstractArray`, or `Generator`.
- `ucon` : The constraint upper bound. Can either be `Number`, `AbstractArray`, or `Generator`.
- `name` : When given as `Val(:name)`, registers the constraint in `core` for later retrieval as `core.name` or `model.name`. See [`@add_con`](@ref) for the idiomatic named interface.
- `tag`  : User-defined metadata attached to the constraint block.

## Example
```julia
julia> using ExaModels

julia> c = ExaCore();

julia> c, x = add_var(c, 10);

julia> c, con = add_con(c, x[i] + x[i+1] for i=1:9; lcon = -1, ucon = (1+i for i=1:9));

julia> con
Constraint

  g♭ ≤ [g(x,i)]_{i ∈ I} ≤ g♯

  g(x,i) = x[i] + x[i + 1]

  where |I| = 9
```

Empty constraint with augmentation:
```jldoctest
julia> using ExaModels

julia> c = ExaCore();

julia> c, x = add_var(c, 10);

julia> c, g = add_con(c, 9; lcon = -1.0, ucon = 1.0);

julia> c, _ = add_con!(c, g, i => x[i] + x[i+1] for i = 1:9);

julia> g
Constraint

  g♭ ≤ [g(x,i)]_{i ∈ I} ≤ g♯

  g(x,i) = 0

  where |I| = 9
```
"""
function add_con(
        c::C,
        ns...;
        tag = nothing,
        name = nothing,
        start = zero(T),
        lcon = zero(T),
        ucon = zero(T),
        kwargs...
    ) where {T, C <: ExaCore{T}}

    gen = _get_generator(ns)
    dims = _get_con_dims(ns)
    gen = _adapt_gen(gen)
    f, pars = _get_function_and_iter(T, gen, c)

    return _add_con_route(c.cons, c, f, pars, dims, start, lcon, ucon, name, tag)
end

@inline _get_generator(ns) = (Null(nothing) for _ in _empty_con_itr(ns))
@inline _get_generator(gen::Tuple{G}) where {G <: Base.Generator} = gen[1]
@inline _get_generator(n::Tuple{N}) where {N <: AbstractNode} = (n[1] for _ in 1:1)
@inline _get_generator(n::Tuple{E, I}) where {E <: AbstractNode, I} = n

# Infer constraint dims from the original arguments, preserving range start info.
@inline _get_con_dims(ns) = ns
@inline _get_con_dims(gen::Tuple{G}) where {G <: Base.Generator} = _infer_subexpr_dims(gen[1].iter)
@inline _get_con_dims(n::Tuple{N}) where {N <: AbstractNode} = (1,)
@inline _get_con_dims(n::Tuple{E, I}) where {E <: AbstractNode, I} = _infer_subexpr_dims(n[2])

# Build an iterator for empty constraints: 1:n for 1D, collected ProductIterator for multi-dim.
_empty_con_itr(ns::Tuple{Any}) = 1:_length(ns[1])
_empty_con_itr(ns::Tuple) = collect(Iterators.product(map(n -> 1:_length(n), ns)...))

# Extract simd function and iterator from a generator
function _get_function_and_iter(::Type{T}, gen::Base.Generator, c) where {T}
    f = _block_simdfunction(c.cons, T, gen.f(DataSource()), c.ncon, c.nnzj, c.nnzh)
    pars = gen.iter
    return f, pars
end
function _get_function_and_iter(::Type{T}, gen::Tuple{E, I}, c) where {T, E <: AbstractNode, I}
    f = _block_simdfunction(c.cons, T, gen[1], c.ncon, c.nnzj, c.nnzh)
    pars = gen[2]
    return f, pars
end

# Concrete storage adds a block through code specialized on it. Dynamic storage
# adds it through code compiled once and not specialized on the block's function,
# whose type is the whole expression tree (see `_simdfunction_dyn`); both run the
# same body.
@inline _add_con_route(::Tuple, c, f, pars, dims, start, lcon, ucon, name, tag) =
    _add_con(c, f, pars, dims, start, lcon, ucon, name, tag)
@inline function _add_con_route(::Vector{Any}, c, f, pars, dims, start, lcon, ucon, name, tag)
    core, h = _add_con_dyn(c, f, pars, length(pars), dims, start, lcon, ucon, name, tag)
    return _same_core(_core_changes(c, pars, start, lcon, ucon), c, core), h
end
Base.@nospecializeinfer _add_con_dyn(
    c, @nospecialize(f), @nospecialize(pars), @nospecialize(nitr), @nospecialize(dims), @nospecialize(start),
    @nospecialize(lcon), @nospecialize(ucon), @nospecialize(name), @nospecialize(tag),
) =
    @inline _add_con_body(c, f, pars, nitr, dims, start, lcon, ucon, name, tag)
@inline _add_aug_route(::Tuple, c, f, pars, dims, tag) = _add_con!(c, f, pars, dims, tag)
@inline function _add_aug_route(::Vector{Any}, c, f, pars, dims, tag)
    core, h = _add_aug_dyn(c, f, pars, length(pars), dims, tag)
    return _same_core(_core_changes(c, pars), c, core), h
end
Base.@nospecializeinfer _add_aug_dyn(
    c, @nospecialize(f), @nospecialize(pars), @nospecialize(nitr), @nospecialize(dims), @nospecialize(tag),
) =
    @inline _add_aug_body(c, f, pars, nitr, dims, tag)

# In dynamic storage a block's function is not known to inference (see
# `_simdfunction_dyn`), so the core the add bodies return is inferred as abstract,
# and a model builder that threads the core through many adds is then inferred
# against an abstract core at every later add. The core's type does not change
# across an add in dynamic storage (the block lists are `Vector{Any}`) unless
# something deferred enters it: an iterator, a start or a bound that waits for an
# argument, or counters that an earlier deferred block left as nodes. That is
# read from the types, so the assertion is chosen at compile time.
@inline _core_changes(c, xs...) = _anyarg(
    c.ncon, c.nconaug, c.nobj, c.nnzg, c.nnzj, c.nnzh, c.y0, c.lcon, c.ucon, xs...,
)
@inline _same_core(::Val{false}, c::C, core) where {C} = core::C
@inline _same_core(::Val{true}, c, core) = core

# The family decision is a runtime call in dynamic storage. Calling it through
# a barrier keeps inference from walking the merge code for an unknown block.
@inline _merge_block_via(::Tuple, c, f, pars, dims, tag) = _merge_block(c, f, pars, dims, tag)
Base.@nospecializeinfer _merge_block_via(
    ::Vector{Any}, c, @nospecialize(f), @nospecialize(pars), @nospecialize(dims), @nospecialize(tag),
) =
    Base.inferencebarrier(_merge_block)(c, f, pars, dims, tag)::Union{Nothing, Tuple{Vector{Any}, Int, Int}}
@inline _merge_obj_via(::Tuple, c, f, pars) = _merge_obj(c, f, pars)
Base.@nospecializeinfer _merge_obj_via(::Vector{Any}, c, @nospecialize(f), @nospecialize(pars)) =
    Base.inferencebarrier(_merge_obj)(c, f, pars)::Union{Nothing, Tuple{Vector{Any}, Int, Int}}

_add_con(c, f, pars, dims, start, lcon, ucon, name, tag) =
    _add_con_body(c, f, pars, length(pars), dims, start, lcon, ucon, name, tag)
@inline function _add_con_body(c, f, pars, nitr, dims, start, lcon, ucon, name, tag)
    o = c.ncon
    ncon = c.ncon + nitr

    # the family decision first: the bound vectors below are grown in place,
    # so nothing may be appended before it has succeeded
    m = _merge_block_via(c.cons, c, f, pars, dims, tag)

    y0 = _append_slot(c.backend, c.y0, start, nitr)
    lcon = _append_slot(c.backend, c.lcon, lcon, nitr)
    ucon = _append_slot(c.backend, c.ucon, ucon, nitr)

    con = Constraint(f, _add_time_iter(pars, c.backend), o, dims, tag)

    # merged into a family, the per-row nnz steps come back from the merge;
    # statically non-mergeable (`m === nothing`), the block is stored plain
    cons, s1, s2 = m === nothing ? (_prep(c.cons, con), f.o1step, f.o2step) : m
    core = ExaCore(
        c; ncon = ncon, nnzj = c.nnzj + nitr * s1, nnzh = c.nnzh + nitr * s2, y0 = y0,
        lcon = lcon, ucon = ucon, cons = cons, refs = add_refs(c.refs, name, con)
    )
    return core, _user_handle(c.refs, con)
end


"""
    add_con!(core, c1, generator; tag = nothing)

Augments the existing constraint `c1` by adding extra expression terms to a subset of its
rows, and returns `(core, ConstraintAugmentation)`.

This is the primary mechanism for building constraints that aggregate contributions from
multiple data sources — for example, nodal power-balance constraints that sum flows over
all arcs incident to each bus.  Each call to `add_con!` appends one new "augmentation
layer"; multiple layers for the same base constraint are summed at evaluation time.

The bounds (`lcon`/`ucon`) remain those set on the original `c1` and **cannot** be changed
via `add_con!`.

## Arguments
- `core`: The [`ExaCore`](@ref) to modify.
- `c1`: The base [`Constraint`](@ref) (or a previous [`ConstraintAugmentation`](@ref)) whose rows are being augmented.
- `generator`: A `Base.Generator` yielding `idx => expr` pairs, where
  - `idx` is an index (or tuple of indices) into `c1` identifying which constraint row receives the term, and
  - `expr` is the scalar expression to add to that row.

## Notes
- The index `idx` must be a valid index of `c1`'s iterator (e.g. an integer for a 1-D
  constraint, or a tuple `(i, j)` for a multi-dimensional one).
- One generator element maps to one non-zero Jacobian row; elements with the same `idx`
  are accumulated.
- The iterator of the generator becomes the SIMD work set, so performance is best when it
  is a contiguous collection (array, range, or product iterator).

## Example


Single-index augmentation — add `sin(x[i+1])` to constraint rows 4, 5, 6:

```julia
julia> using ExaModels

julia> c = ExaCore();

julia> c, x = add_var(c, 10);

julia> c, c1 = add_con(c, x[i] + x[i+1] for i=1:9; lcon = -1, ucon = (1+i for i=1:9));

julia> c, c2 = add_con!(c, c1, i => sin(x[i+1]) for i=4:6);

julia> c2
Constraint Augmentation

  g♭ ≤ (...) + ∑_{i ∈ I} h(x,i) ≤ g♯

  h(x,i) = sin(x[i.1 + 1])

  where |I| = 3
```

Multi-source augmentation (typical power-flow use case) — accumulate arc flows into bus
balance constraints:

```julia
c, bus = add_con(c, pd[b.i] + gs[b.i]*vm[b.i]^2 for b in data.bus)   # one row per bus
add_con!(c, bus, arc.bus => p[arc.i] for arc in data.arc)              # add arc flows
add_con!(c, bus, gen.bus => -pg[gen.i] for gen in data.gen)            # subtract generation
```
"""
function add_con!(c::C, c1, gen::Base.Generator; tag = nothing) where {T, C <: ExaCore{T}}

    gen = _adapt_gen(gen)
    f = _block_simdfunction(c.cons, T, gen.f(DataSource()), offset0(c1, 0), c.nnzj, c.nnzh)
    pars = gen.iter

    return _add_aug_route(c.cons, c, f, pars, _constraint_dims(c1), tag)
end

"""
    add_con!(core::ExaCore, gen::Base.Generator; tag = nothing)

Two-argument form of [`add_con!`](@ref) supporting the `constraint[idx] += expr` sugar.
The generator must use the pattern `g[idx] += expr for ... in itr`, where `g` is an
existing [`Constraint`](@ref) or [`ConstraintAugmentation`](@ref).

Equivalent to `add_con!(core, g, idx => expr for ... in itr)`.

## Example
```julia
c = ExaCore()
c, x = add_var(c, 10)
c, g = add_con(c, 9; lcon = -1.0, ucon = 1.0)
c, _ = add_con!(c, g[i] += x[i] + x[i+1] for i = 1:9)
```
"""
function add_con!(c::ExaCore{T}, gen::Base.Generator; tag = nothing) where {T}
    gen = _adapt_gen(gen)

    # Probe the generator: the result is a ConAugPair which carries the target
    # constraint alongside the index/expression pair.
    probe = gen.f(DataSource())
    probe isa ConAugPair || error(
        "add_con! two-argument form requires `constraint[idx] += expr` syntax " *
            "in the generator body"
    )
    con = probe.con

    # The generator yields ConAugPair values; replace_T unwraps them to plain
    # Pairs before SIMDFunction stores them, so offset0 dispatch is unchanged.
    return add_con!(c, con, gen; tag)
end

# Extract the dimensions of the original constraint's iterator.
# Use Base.size(c.itr) rather than transforming c.size: the itr is always shaped
# correctly (1D range or N-dim array), and Base.size returns concrete Int lengths
# which is required for type-stable dispatch in juliac AOT compilation.
_constraint_dims(c::Constraint) = Base.size(c.itr)
_constraint_dims(c::ConstraintAugmentation) = c.dims

_add_con!(c, f, pars, dims, tag) = _add_aug_body(c, f, pars, length(pars), dims, tag)
@inline function _add_aug_body(c, f, pars, nitr, dims, tag)
    oa = c.nconaug
    nconaug = c.nconaug + nitr
    con = ConstraintAugmentation(f, _add_time_iter(pars, c.backend), oa, dims, tag)

    # augmentations stay plain on every backend: on device their accumulation
    # goes through the extension's collision-handling pipeline, and merging
    # them on host only would make a model's nnz counts backend-dependent
    nnzj = c.nnzj + nitr * f.o1step
    nnzh = c.nnzh + nitr * f.o2step
    return (ExaCore(c; nconaug = nconaug, nnzj = nnzj, nnzh = nnzh, cons = _prep(c.cons, con)), _user_handle(c.refs, con))
end

# Helper to infer dimensions from iterator
_infer_subexpr_dims(itr::AbstractRange) = (itr,)
_infer_subexpr_dims(itr::AbstractArray) = Base.size(itr)
_infer_subexpr_dims(itr::Base.Iterators.ProductIterator) = itr.iterators
_infer_subexpr_dims(itr) = (length(collect(itr)),)  # fallback

"""
    add_expr(core, generator; name = nothing, tag = nothing)

Creates a subexpression from a `generator` and returns `(core, Expression)`.
The expression is stored for direct substitution (inlining) when indexed — no auxiliary
variables or constraints are added to the problem. Indexing it with a symbolic index
(`s[i]` inside a generator) requires the iterator's element at index `k` to be `k`
itself, as for `1:n` or `[(i, k) for i in 1:N, k in 1:K]`; otherwise it throws an
`ArgumentError`.

## Keyword Arguments
- `name`: When given as `Val(:name)`, registers the subexpression in `core` for later retrieval as `core.name` or `model.name`. See [`@add_expr`](@ref) for the idiomatic named interface.
- `tag` : User-defined metadata attached to the expression.
- `lift`: introduce the subexpression as a variable pinned by a defining
  equality constraint (adds rows and columns; 1-D iterators only). Takes
  precedence over `buffered`, which is ignored when `lift = true`.
- `start`: starting point for the lifted variable when `lift = true`.
- `buffered`: When `true` (or `Val(true)`), returns a [`BufferedExpression`](@ref):
  each element is evaluated once per model evaluation into a dedicated buffer
  slot, and indexing produces a shallow leaf node referencing the slot instead
  of splicing the subexpression tree into the use site. This keeps compilation
  cost additive in the nesting depth of expression trees. Prefer the default
  (inlining) for subexpressions used once or twice at shallow depth, and
  `buffered = true` for subexpressions that are shared across many use sites
  or nested in other subexpressions.

## Example
```julia
julia> using ExaModels

julia> c = ExaCore();

julia> c, x = add_var(c, 10);

julia> c, s = add_expr(c, x[i]^2 for i in 1:10);

julia> s
Subexpression (reduced)

  s ∈ R^{10}
  s(x,i) = x[i]^2

julia> c, _ = add_obj(c, s[i] + s[i+1] for i in 1:9);
```

## Multi-dimensional example

```julia
c = ExaCore()
c, x = add_var(c, 1:N, 1:K)
itr = [(i, k) for i in 1:N, k in 1:K]
c, s = add_expr(c, x[i, k]^2 for (i, k) in itr)
# s[i, k] substitutes x[i,k]^2 directly
```
"""
function add_expr(
        c::C, gen::Base.Generator; name = nothing, tag = nothing,
        lift = false, buffered = Val(false), start = zero(T)
    ) where {T, C <: ExaCore{T}}
    # `lift = true` introduces the subexpression as a VARIABLE pinned by a
    # defining equality constraint; `buffered = true` evaluates it once per
    # row into a θ-backed buffer (subexpr.jl); the default splices the node
    # tree at every reference site.
    return _add_expr_route(_kw_val(lift), c, gen, _kw_val(buffered), name, tag, start)
end
@inline _kw_val(b::Bool) = Val(b)
@inline _kw_val(b::Val) = b
@inline _add_expr_route(::Val{true}, c, gen, buffered, name, tag, start) =
    _add_expr_lifted(c, gen, name, tag, start)
@inline _add_expr_route(::Val{false}, c, gen, buffered, name, tag, start) =
    _add_expr(c, gen, buffered, name, tag)

@inline function _add_expr(c::C, gen, ::Val{false}, name, tag) where {T, C <: ExaCore{T}}
    ns = _infer_subexpr_dims(gen.iter)

    gen = _adapt_gen(gen)
    n = length(gen.iter)

    # Store the body as a node, built once against a `DataSource`, rather than
    # as the generator's closure — see `_reindex` in graph.jl.
    ex = Expression(ns, n, gen.f(DataSource()), collect(gen.iter), tag)
    return (ExaCore(c; refs = add_refs(c.refs, name, ex)), _user_handle(c.refs, ex))
end

function _add_expr_lifted(c::ExaCore{T}, gen::Base.Generator, name, tag, start) where {T}
    gen = _adapt_gen(gen)
    data = collect(gen.iter)
    n = length(data)
    c, v = add_var(c, n; start = start, name = name, tag = tag)
    f = gen.f
    c, _ = add_con(c, (v[t[1]] - f(t[2]) for t in collect(zip(1:n, data))); lcon = zero(T), ucon = zero(T))
    return c, v
end

@inline function _add_expr(c::C, gen, ::Val{true}, name, tag) where {T, C <: ExaCore{T}}
    ns = _infer_subexpr_dims(gen.iter)

    gen = _adapt_gen(gen)
    n = length(gen.iter)

    o = c.npar
    f = _stage_simdfunction(T, gen)
    stage = SubexprStage(f, convert_array(collect(gen.iter), c.backend), o)
    θ = append!(c.backend, c.θ, zero(T), n)
    ex = BufferedExpression(ns, n, o, gen.f, tag)
    return (
        ExaCore(
            c;
            subexprs = (stage, c.subexprs...),
            θ = θ,
            npar = c.npar + n,
            refs = add_refs(c.refs, name, ex),
        ),
        ex,
    )
end

# ── add_expr!: term extraction ───────────────────────────────────────────────
#
# Terms are traced per CONCRETE data element (unlike add_expr, which traces one
# symbolic tree against a DataSource), so index leaves carry plain Ints and the
# affine structure can be read off the tiny node tree directly.  The tree never
# reaches a kernel: it is consumed here, at build time, into flat (slot, source,
# weight) tables.

_sum_scalar(x::Real) = x
_sum_scalar(::Constant{V}) where {V} = V
_sum_scalar(x::Null) = x.value === nothing ? false : x.value
_sum_scalar(x) = nothing

function _sum_term!(tj, ts, tw, initv, j, ex, coef)
    v = _sum_scalar(ex)
    v === nothing && throw(
        ArgumentError(
            "add_expr! terms must be affine combinations of buffered " *
                "subexpression slots and variables with constant coefficients; " *
                "got a $(typeof(ex)) leaf",
        ),
    )
    initv[j] += coef * v
    return nothing
end
function _sum_term!(tj, ts, tw, initv, j, ex::SubexprNode{<:Integer}, coef)
    push!(tj, j); push!(ts, -Int(ex.i)); push!(tw, coef)
    return nothing
end
function _sum_term!(tj, ts, tw, initv, j, ex::Var{<:Integer}, coef)
    push!(tj, j); push!(ts, Int(ex.i)); push!(tw, coef)
    return nothing
end
_sum_term!(tj, ts, tw, initv, j, ex::ParameterNode, coef) = throw(
    ArgumentError(
        "add_expr! does not support parameter sources or parameter-dependent " *
            "weights; evaluate the parameter-dependent part in a buffered add_expr " *
            "stage and sum over its slots instead",
    ),
)
_sum_term!(tj, ts, tw, initv, j, ex::SubexprNode, coef) = throw(
    ArgumentError(
        "add_expr! indices must be data values, not symbolic expressions " *
            "(the slot index of every term must be known at build time)",
    ),
)
_sum_term!(tj, ts, tw, initv, j, ex::Var, coef) = throw(
    ArgumentError(
        "add_expr! indices must be data values, not symbolic expressions " *
            "(the variable index of every term must be known at build time)",
    ),
)
function _sum_term!(tj, ts, tw, initv, j, ex::SumNode, coef)
    for inner in ex.inners
        _sum_term!(tj, ts, tw, initv, j, inner, coef)
    end
    return nothing
end
function _sum_term!(tj, ts, tw, initv, j, ex::Node1{F}, coef) where {F}
    F === typeof(-) && return _sum_term!(tj, ts, tw, initv, j, ex.inner, -coef)
    F === typeof(+) && return _sum_term!(tj, ts, tw, initv, j, ex.inner, coef)
    throw(
        ArgumentError(
            "add_expr! terms must be affine; the unary function $(F.instance) is not",
        ),
    )
end
function _sum_term!(tj, ts, tw, initv, j, ex::Node2{F}, coef) where {F}
    if F === typeof(+)
        _sum_term!(tj, ts, tw, initv, j, ex.inner1, coef)
        _sum_term!(tj, ts, tw, initv, j, ex.inner2, coef)
    elseif F === typeof(-)
        _sum_term!(tj, ts, tw, initv, j, ex.inner1, coef)
        _sum_term!(tj, ts, tw, initv, j, ex.inner2, -coef)
    elseif F === typeof(*)
        a = _sum_scalar(ex.inner1)
        b = _sum_scalar(ex.inner2)
        if a !== nothing
            _sum_term!(tj, ts, tw, initv, j, ex.inner2, coef * a)
        elseif b !== nothing
            _sum_term!(tj, ts, tw, initv, j, ex.inner1, coef * b)
        else
            throw(
                ArgumentError(
                    "add_expr! terms must be affine; a product of two " *
                        "non-constant expressions is not. Sum over buffered " *
                        "subexpression slots (`add_expr(...; buffered = true)`) " *
                        "or variables: an unbuffered subexpression inlines its " *
                        "whole tree here.",
                ),
            )
        end
    elseif F === typeof(/)
        b = _sum_scalar(ex.inner2)
        b === nothing && throw(
            ArgumentError(
                "add_expr! terms must be affine; division by a non-constant " *
                    "expression is not",
            ),
        )
        _sum_term!(tj, ts, tw, initv, j, ex.inner1, coef / b)
    else
        throw(
            ArgumentError(
                "add_expr! terms must be affine; the binary function $(F.instance) is not",
            ),
        )
    end
    return nothing
end

"""
    add_expr!(core, v, pairs)

Augments the buffered subexpression `v` in place: for each `j => term` in
`pairs`, `term` is added to `v[j]`, and every consumer of `v` (constraints,
objectives and buffered subexpressions already added, as well as later ones)
sees the augmented value.  Returns `(core, v)`.  Like [`add_con!`](@ref) for
constraint rows, each call is one layer with its own iterator, and layers sum.

Each `term` is an affine combination with constant coefficients of buffered
subexpression elements (`s[k]`) and variables (`x[i]`), including sums of such
terms written with [`exa_sum`](@ref); plain numbers fold into a constant.
Indices must be data values (every term's structure is resolved at build
time).  The terms are stored as data (one index-table stage per call
regardless of the term count), so a slot that sums thousands of elements
costs no kernel compilation.  Any number of terms may target the same slot
and slices may be ragged.  A layer may not read `v` itself.

Typical use is the group-partially-separable pattern: buffer the element
functions with `add_expr(...; buffered = true)`, create the group values
from their constant parts, and add each group's `Σ w·element + Σ a·x` with
one `add_expr!` per data source.

```julia
@add_var(c, x, nv)
@add_expr(c, e, x[d.i] * x[d.j] for d in elems; buffered = true)
@add_expr(c, v, b[g] for g in 1:ngroups; buffered = true)
@add_expr!(c, v, d.g => d.w * e[d.k] for d in terms)
@add_obj(c, (v[g])^2 for g in 1:ngroups)
```

The layer is evaluated right after the newest of `v` and its sources.  A
buffered subexpression that reads `v` and was added before one of the
layer's sources would therefore read `v` before the layer: that is an
`ArgumentError` (add the layer first, or buffer the sources earlier).

Supports the NLPModels evaluation API through second order on the host and
on KernelAbstractions backends, with the same restrictions as other buffered
subexpressions (no oracles, no `prod = true`, `jprod_nln!`/`jtprod_nln!`
host-only).  The returned core's stage tuple is rebuilt from a vector, so its
type is not inferable from the call: later `add_*` calls on that core
dispatch dynamically, and a model builder that calls `add_expr!` is not
compilable under `juliac --trim=safe`; use it at the build layer.
"""
function add_expr!(c::C, v::BufferedExpression, pairs) where {T, C <: ExaCore{T}}
    nn = v.length
    o = c.npar                      # hidden slots the previous owner moves to
    tj = Int[]
    ts = Int[]
    tw = T[]
    initv = zeros(T, nn)            # constant parts of the terms
    for p in pairs
        p isa Pair || throw(
            ArgumentError("add_expr! expects `index => term` pairs; got $(typeof(p))"),
        )
        j = _expr_target(v, first(p))
        _sum_term!(tj, ts, tw, initv, j, last(p), one(T))
    end
    vlo, vhi = v.offset + 1, v.offset + nn
    for s in ts
        s < 0 && -s > o &&
            throw(ArgumentError("add_expr! source slot θ[$(-s)] does not exist yet"))
        s < 0 && vlo <= -s <= vhi &&
            throw(ArgumentError("add_expr! layer reads the expression it augments (θ[$(-s)])"))
        s > 0 && s > c.nvar &&
            throw(ArgumentError("add_expr! source variable x[$s] does not exist"))
    end
    stages = collect(Any, c.subexprs)                       # newest first
    oi = findfirst(st -> st.offset == v.offset, stages)
    (oi === nothing || _stage_len(stages[oi]) != nn) && throw(
        ArgumentError("add_expr! target is not a buffered subexpression of this core"),
    )
    # the layer takes over v's slots; the previous owner moves to the hidden slots
    stages[oi] = _relocated(stages[oi], o)
    # every θ slot a source reads comes from an older stage, so the layer goes
    # immediately newer than the newest of {owner, source owners}
    pos = oi
    for s in ts
        s < 0 || continue
        k = findfirst(st -> st.offset < -s <= st.offset + _stage_len(st), stages)
        k === nothing && throw(ArgumentError("add_expr! source slot θ[$(-s)] belongs to no stage"))
        pos = min(pos, k)
    end
    # a stage older than the layer that reads v would see it before the layer
    for k in pos:length(stages)
        k == oi && continue
        _, cols = _stage_jac_structure(T, _host_block(stages[k]))
        any(cc -> cc < 0 && vlo <= -cc <= vhi, cols) && throw(
            ArgumentError(
                "add_expr! target is read by a buffered subexpression added before " *
                    "one of the layer's sources; add the layer first or buffer the sources earlier",
            ),
        )
    end
    # the layer: identity over the relocated owner, constant parts, then the terms
    for j in 1:nn
        push!(tj, j); push!(ts, -(o + j)); push!(tw, one(T))
    end
    counts = zeros(Int, nn)
    for j in tj
        counts[j] += 1
    end
    ptr = Vector{Int}(undef, nn + 1)
    ptr[1] = 1
    for j in 1:nn
        ptr[j + 1] = ptr[j] + counts[j]
    end
    perm = sortperm(tj)
    layer = SubexprSumStage(
        v.offset,
        nn,
        convert_array(initv, c.backend),
        convert_array(ptr, c.backend),
        convert_array(ts[perm], c.backend),
        convert_array(tw[perm], c.backend),
    )
    insert!(stages, pos, layer)
    θ = append!(c.backend, c.θ, zero(T), nn)
    return ExaCore(c; subexprs = Tuple(stages), θ = θ, npar = c.npar + nn), v
end

# a target index of `add_expr!`, as a 1-based slot number within `v`
function _expr_target(v::BufferedExpression, i::Integer)
    j = Int(i) - _start(v.size[1]) + 1
    1 <= j <= v.length ||
        throw(ArgumentError("add_expr! destination index $i is outside the expression's range"))
    return j
end
function _expr_target(v::BufferedExpression, is::Tuple)
    length(is) == length(v.size) ||
        throw(ArgumentError("add_expr! destination index $is has the wrong number of dimensions"))
    all(i -> i isa Integer, is) ||
        throw(ArgumentError("add_expr! destination indices must be data values; got $is"))
    j = idxx(is .- (_start.(v.size) .- 1), _length.(v.size))
    1 <= j <= v.length ||
        throw(ArgumentError("add_expr! destination index $is is outside the expression's range"))
    return j
end
_expr_target(v::BufferedExpression, i) = throw(
    ArgumentError("add_expr! destination indices must be data values, not symbolic expressions; got $(typeof(i))"),
)

# the same stage writing to another θ range
_relocated(s::SubexprStage, o) = SubexprStage(s.f, s.itr, o)
_relocated(s::SubexprSumStage, o) = SubexprSumStage(o, s.n, s.init, s.ptr, s.src, s.w)

# A model's blocks live in a tuple, and every evaluation walks it by dispatch
# recursion. Past 32 blocks inference stops specializing that recursion (the
# same cliff `Base.Any32` exists for): each level is dynamically dispatched
# and re-splats the remaining blocks, so one walk costs quadratic in the block
# count. The `_LongTuple` methods below take over from 33 blocks on: they
# materialize the blocks once per walk with `Any[t...]` (the splat is linear
# and boxes each block once, where indexing the tuple itself re-boxes per
# access and stays quadratic) and then pay one dynamic call per block, in the
# same (last-to-first) order. Short
# tuples keep the fully static recursive methods, which `juliac --trim=safe`
# compilation relies on.
const _LongTuple = Tuple{
    Any, Any, Any, Any, Any, Any, Any, Any, Any, Any, Any,
    Any, Any, Any, Any, Any, Any, Any, Any, Any, Any, Any,
    Any, Any, Any, Any, Any, Any, Any, Any, Any, Any, Any,
    Vararg{Any},
}

function jac_structure!(m::AbstractExaModel{T}, rows::AbstractVector, cols::AbstractVector) where {T}
    _jac_structure_impl!(m, _subexprs(m), rows, cols)
    return rows, cols
end

@inline _jac_structure_impl!(m::AbstractExaModel{T}, ::Tuple{}, rows, cols) where {T} =
    _jac_structure!(T, m.cons, rows, cols)
@inline function _jac_structure_impl!(m::AbstractExaModel, ::Tuple, rows, cols)
    copyto!(rows, m.sjac.rows)
    copyto!(cols, m.sjac.cols)
    return rows, cols
end

_jac_structure!(T, cons::Tuple{}, rows, cols) = nothing
@inline function _jac_structure!(T, cons::Tuple, rows, cols)
    _jac_structure!(T, Base.tail(cons), rows, cols)
    return sjacobian!(rows, cols, first(cons), NaNSource{T}(), NaNSource{T}(), T(NaN))
end
function _jac_structure!(T, cons::_LongTuple, rows, cols)
    blocks = Any[cons...]
    for i in length(blocks):-1:1
        sjacobian!(rows, cols, blocks[i], NaNSource{T}(), NaNSource{T}(), T(NaN))
    end
    return
end

function hess_structure!(m::AbstractExaModel{T}, rows::AbstractVector, cols::AbstractVector) where {T}
    _hess_structure_impl!(m, _subexprs(m), rows, cols)
    return rows, cols
end

@inline function _hess_structure_impl!(m::AbstractExaModel{T}, ::Tuple{}, rows, cols) where {T}
    _obj_hess_structure!(T, m.objs, rows, cols)
    _con_hess_structure!(T, m.cons, rows, cols)
    return rows, cols
end
@inline function _hess_structure_impl!(m::AbstractExaModel, ::Tuple, rows, cols)
    copyto!(rows, m.shess.rows)
    copyto!(cols, m.shess.cols)
    return rows, cols
end

_obj_hess_structure!(T, objs::Tuple{}, rows, cols) = nothing
@inline function _obj_hess_structure!(T, objs::Tuple, rows, cols)
    _obj_hess_structure!(T, Base.tail(objs), rows, cols)
    return shessian!(rows, cols, first(objs), NaNSource{T}(), NaNSource{T}(), T(NaN), T(NaN))
end
function _obj_hess_structure!(T, objs::_LongTuple, rows, cols)
    blocks = Any[objs...]
    for i in length(blocks):-1:1
        shessian!(rows, cols, blocks[i], NaNSource{T}(), NaNSource{T}(), T(NaN), T(NaN))
    end
    return
end

_con_hess_structure!(T, cons::Tuple{}, rows, cols) = nothing
@inline function _con_hess_structure!(T, cons::Tuple, rows, cols)
    _con_hess_structure!(T, Base.tail(cons), rows, cols)
    return shessian!(rows, cols, first(cons), NaNSource{T}(), NaNSource{T}(), T(NaN), T(NaN))
end
function _con_hess_structure!(T, cons::_LongTuple, rows, cols)
    blocks = Any[cons...]
    for i in length(blocks):-1:1
        shessian!(rows, cols, blocks[i], NaNSource{T}(), NaNSource{T}(), T(NaN), T(NaN))
    end
    return
end

# Buffered-subexpression access: only ExaModel carries stages (oracle models
# are guarded at build time), so other AbstractExaModels fall back to ().
@inline _subexprs(m::ExaModel) = m.subexprs
@inline _subexprs(m::AbstractExaModel) = ()

function obj(m::AbstractExaModel, x::AbstractVector)
    _sync_subexprs!(_subexprs(m), x, m.θ)
    return _obj(m.objs, x, m.θ)
end

# Walked with `Base.tail`, like the other block walkers: destructuring the
# argument as `(obj, objs...)` goes through `Base.rest`, which is not inferred
# for more than 10 remaining blocks, so `juliac --trim=safe` rejects models
# with 12 to 32 objective blocks.
@inline function _obj(objs::Tuple, x, θ)
    s = _obj(Base.tail(objs), x, θ)
    return s + _obj_block(first(objs), x, θ)
end

@inline _obj(obj::Tuple{}, x, θ) = zero(eltype(x))

# `_obj_block` keeps the row loop compiled per block type, so the dynamic
# long-tuple walk pays one dynamic call per block, not per row.
@inline function _obj_block(obj, x, θ)
    s = zero(eltype(x))
    for i in obj.itr
        s += obj.f(i, x, θ)
    end
    return s
end
function _obj(objs::_LongTuple, x, θ)
    s = zero(eltype(x))
    blocks = Any[objs...]
    for i in length(blocks):-1:1
        s += _obj_block(blocks[i], x, θ)
    end
    return s
end

function cons_nln!(m::AbstractExaModel, x::AbstractVector, g::AbstractVector)
    fill!(g, zero(eltype(g)))
    _sync_subexprs!(_subexprs(m), x, m.θ)
    _cons_nln!(m.cons, x, m.θ, g)
    return g
end

@inline function _cons_nln!(cons::Tuple, x, θ, g)
    _cons_nln!(Base.tail(cons), x, θ, g)
    return _cons_rows!(g, first(cons), x, θ)
end
_cons_nln!(cons::Tuple{}, x, θ, g) = nothing
function _cons_nln!(cons::_LongTuple, x, θ, g)
    blocks = Any[cons...]
    for i in length(blocks):-1:1
        _cons_rows!(g, blocks[i], x, θ)
    end
    return nothing
end

# per-block row loop; merged segmented blocks override this (merge.jl)
@inline function _cons_rows!(g, con, x, θ)
    @simd for i in eachindex(con.itr)
        g[offset0(con, i)] += con.f(con.itr[i], x, θ)
    end
    return nothing
end


function grad!(m::AbstractExaModel, x::AbstractVector, f::AbstractVector)
    fill!(f, zero(eltype(f)))
    _grad_impl!(m, _subexprs(m), x, f)
    return f
end

@inline _grad_impl!(m, ::Tuple{}, x, f) = _grad!(m.objs, x, m.θ, f)
@inline function _grad_impl!(m, stages::Tuple, x, f)
    _sync_subexprs!(stages, x, m.θ)
    fill!(m.abuf, zero(eltype(m.abuf)))
    t = GradTarget(f, m.abuf)
    _grad!(m.objs, x, m.θ, t)
    _reverse_subexprs!(stages, x, m.θ, t)
    return nothing
end

@inline function _grad!(objs::Tuple, x, θ, f)
    _grad!(Base.tail(objs), x, θ, f)
    return gradient!(f, first(objs), x, θ, one(eltype(f)))
end
_grad!(objs::Tuple{}, x, θ, f) = nothing
function _grad!(objs::_LongTuple, x, θ, f)
    blocks = Any[objs...]
    for i in length(blocks):-1:1
        gradient!(f, blocks[i], x, θ, one(eltype(f)))
    end
    return nothing
end

function jac_coord!(m::AbstractExaModel, x::AbstractVector, jac::AbstractVector)
    _jac_coord_impl!(m, _subexprs(m), x, jac)
    return jac
end

@inline function _jac_coord_impl!(m, ::Tuple{}, x, jac)
    fill!(jac, zero(eltype(jac)))
    _jac_coord!(m.cons, x, m.θ, jac)
    return jac
end
@inline function _jac_coord_impl!(m, stages::Tuple, x, jac)
    _sync_subexprs!(stages, x, m.θ)
    _jac_coord_subexpr!(m.sjac, stages, m.cons, x, m.θ, jac)
    return jac
end

_jac_coord!(cons::Tuple{}, x, θ, jac) = nothing
@inline function _jac_coord!(cons::Tuple, x, θ, jac)
    _jac_coord!(Base.tail(cons), x, θ, jac)
    return sjacobian!(jac, nothing, first(cons), x, θ, one(eltype(jac)))
end
function _jac_coord!(cons::_LongTuple, x, θ, jac)
    blocks = Any[cons...]
    for i in length(blocks):-1:1
        sjacobian!(jac, nothing, blocks[i], x, θ, one(eltype(jac)))
    end
    return nothing
end

function jprod_nln!(m::AbstractExaModel, x::AbstractVector, v::AbstractVector, Jv::AbstractVector)
    _jprod_impl!(m, _subexprs(m), x, v, Jv)
    return Jv
end
@inline function _jprod_impl!(m, ::Tuple{}, x, v, Jv)
    fill!(Jv, zero(eltype(Jv)))
    _jprod_nln!(m.cons, x, m.θ, v, Jv)
    return Jv
end
@inline function _jprod_impl!(m, stages::Tuple, x, v, Jv)
    sj = m.sjac
    jac_coord!(m, x, sj.vals)
    fill!(Jv, zero(eltype(Jv)))
    @inbounds for k in eachindex(sj.rows)
        Jv[sj.rows[k]] += sj.vals[k] * v[sj.cols[k]]
    end
    return Jv
end

_jprod_nln!(cons::Tuple{}, x, θ, v, Jv) = nothing
@inline function _jprod_nln!(cons::Tuple, x, θ, v, Jv)
    _jprod_nln!(Base.tail(cons), x, θ, v, Jv)
    return sjacobian!((Jv, v), nothing, first(cons), x, θ, one(eltype(Jv)))
end
function _jprod_nln!(cons::_LongTuple, x, θ, v, Jv)
    blocks = Any[cons...]
    for i in length(blocks):-1:1
        sjacobian!((Jv, v), nothing, blocks[i], x, θ, one(eltype(Jv)))
    end
    return nothing
end

function jtprod_nln!(m::AbstractExaModel, x::AbstractVector, v::AbstractVector, Jtv::AbstractVector)
    _jtprod_impl!(m, _subexprs(m), x, v, Jtv)
    return Jtv
end
@inline function _jtprod_impl!(m, ::Tuple{}, x, v, Jtv)
    fill!(Jtv, zero(eltype(Jtv)))
    _jtprod_nln!(m.cons, x, m.θ, v, Jtv)
    return Jtv
end
@inline function _jtprod_impl!(m, stages::Tuple, x, v, Jtv)
    sj = m.sjac
    jac_coord!(m, x, sj.vals)
    fill!(Jtv, zero(eltype(Jtv)))
    @inbounds for k in eachindex(sj.rows)
        Jtv[sj.cols[k]] += sj.vals[k] * v[sj.rows[k]]
    end
    return Jtv
end

_jtprod_nln!(cons::Tuple{}, x, θ, v, Jtv) = nothing
@inline function _jtprod_nln!(cons::Tuple, x, θ, v, Jtv)
    _jtprod_nln!(Base.tail(cons), x, θ, v, Jtv)
    return sjacobian!(nothing, (Jtv, v), first(cons), x, θ, one(eltype(Jtv)))
end
function _jtprod_nln!(cons::_LongTuple, x, θ, v, Jtv)
    blocks = Any[cons...]
    for i in length(blocks):-1:1
        sjacobian!(nothing, (Jtv, v), blocks[i], x, θ, one(eltype(Jtv)))
    end
    return nothing
end

function hess_coord!(
        m::AbstractExaModel,
        x::AbstractVector,
        hess::AbstractVector;
        obj_weight = one(eltype(x)),
    )
    _hess_coord_impl!(m, _subexprs(m), x, nothing, hess, obj_weight)
    return hess
end

function hess_coord!(
        m::AbstractExaModel,
        x::AbstractVector,
        y::AbstractVector,
        hess::AbstractVector;
        obj_weight = one(eltype(x)),
    )
    _hess_coord_impl!(m, _subexprs(m), x, y, hess, obj_weight)
    return hess
end

@inline function _hess_coord_impl!(m, ::Tuple{}, x, y, hess, obj_weight)
    fill!(hess, zero(eltype(hess)))
    _obj_hess_coord!(m.objs, x, m.θ, hess, obj_weight)
    y === nothing || _con_hess_coord!(m.cons, x, m.θ, y, hess, obj_weight)
    return hess
end
@inline function _hess_coord_impl!(m, stages::Tuple, x, y, hess, obj_weight)
    _hess_coord_subexpr!(
        m.shess,
        m.sjac,
        stages,
        m.objs,
        m.cons,
        x,
        m.θ,
        m.abuf,
        hess,
        obj_weight,
        y,
    )
    return hess
end

_obj_hess_coord!(objs::Tuple{}, x, θ, hess, obj_weight) = nothing
@inline function _obj_hess_coord!(objs::Tuple, x, θ, hess, obj_weight)
    _obj_hess_coord!(Base.tail(objs), x, θ, hess, obj_weight)
    return shessian!(hess, nothing, first(objs), x, θ, obj_weight, zero(eltype(hess)))
end
function _obj_hess_coord!(objs::_LongTuple, x, θ, hess, obj_weight)
    blocks = Any[objs...]
    for i in length(blocks):-1:1
        shessian!(hess, nothing, blocks[i], x, θ, obj_weight, zero(eltype(hess)))
    end
    return nothing
end

_con_hess_coord!(cons::Tuple{}, x, θ, y, hess, obj_weight) = nothing
@inline function _con_hess_coord!(cons::Tuple, x, θ, y, hess, obj_weight)
    _con_hess_coord!(Base.tail(cons), x, θ, y, hess, obj_weight)
    return shessian!(hess, nothing, first(cons), x, θ, y, zero(eltype(hess)))
end
function _con_hess_coord!(cons::_LongTuple, x, θ, y, hess, obj_weight)
    blocks = Any[cons...]
    for i in length(blocks):-1:1
        shessian!(hess, nothing, blocks[i], x, θ, y, zero(eltype(hess)))
    end
    return nothing
end

function hprod!(
        m::AbstractExaModel,
        x::AbstractVector,
        v::AbstractVector,
        Hv::AbstractVector;
        obj_weight = one(eltype(x)),
    )
    _hprod_impl!(m, _subexprs(m), x, nothing, v, Hv, obj_weight)
    return Hv
end

function hprod!(
        m::AbstractExaModel,
        x::AbstractVector,
        y::AbstractVector,
        v::AbstractVector,
        Hv::AbstractVector;
        obj_weight = one(eltype(x)),
    )
    _hprod_impl!(m, _subexprs(m), x, y, v, Hv, obj_weight)
    return Hv
end

@inline function _hprod_impl!(m, ::Tuple{}, x, y, v, Hv, obj_weight)
    fill!(Hv, zero(eltype(Hv)))
    _obj_hprod!(m.objs, x, m.θ, v, Hv, obj_weight)
    y === nothing || _con_hprod!(m.cons, x, m.θ, y, v, Hv, obj_weight)
    return Hv
end
# Buffered models: symmetric COO product off the composed Hessian values.
@inline function _hprod_impl!(m, stages::Tuple, x, y, v, Hv, obj_weight)
    sh = m.shess
    if y === nothing
        hess_coord!(m, x, sh.vals; obj_weight = obj_weight)
    else
        hess_coord!(m, x, y, sh.vals; obj_weight = obj_weight)
    end
    fill!(Hv, zero(eltype(Hv)))
    @inbounds for k in eachindex(sh.rows)
        r = sh.rows[k]
        c = sh.cols[k]
        val = sh.vals[k]
        Hv[r] += val * v[c]
        r != c && (Hv[c] += val * v[r])
    end
    return Hv
end

_obj_hprod!(objs::Tuple{}, x, θ, v, Hv, obj_weight) = nothing
@inline function _obj_hprod!(objs::Tuple, x, θ, v, Hv, obj_weight)
    _obj_hprod!(Base.tail(objs), x, θ, v, Hv, obj_weight)
    return shessian!((Hv, v), nothing, first(objs), x, θ, obj_weight, zero(eltype(Hv)))
end
function _obj_hprod!(objs::_LongTuple, x, θ, v, Hv, obj_weight)
    blocks = Any[objs...]
    for i in length(blocks):-1:1
        shessian!((Hv, v), nothing, blocks[i], x, θ, obj_weight, zero(eltype(Hv)))
    end
    return nothing
end

_con_hprod!(cons::Tuple{}, x, θ, y, v, Hv, obj_weight) = nothing
@inline function _con_hprod!(cons::Tuple, x, θ, y, v, Hv, obj_weight)
    _con_hprod!(Base.tail(cons), x, θ, y, v, Hv, obj_weight)
    return shessian!((Hv, v), nothing, first(cons), x, θ, y, zero(eltype(Hv)))
end
function _con_hprod!(cons::_LongTuple, x, θ, y, v, Hv, obj_weight)
    blocks = Any[cons...]
    for i in length(blocks):-1:1
        shessian!((Hv, v), nothing, blocks[i], x, θ, y, zero(eltype(Hv)))
    end
    return nothing
end

@inbounds @inline offset0(a, i) = offset0(a.f, i)
@inbounds @inline offset0(a::Constraint, i) = offset0(a.f, a.itr, i, _constraint_dims(a))
@inbounds @inline offset1(a, i) = offset1(a.f, i)
@inbounds @inline offset2(a, i) = offset2(a.f, i)
# 3-arg form: used by KA extension kernels which receive (f::SIMDFunction, itr, i)
@inbounds @inline offset0(f, itr, i) = offset0(f, i)
@inbounds @inline offset0(f::F, itr, i) where {P <: Pair, F <: SIMDFunction{P}} =
    f.o0 + f.f.first(itr[i], nothing, nothing)
@inbounds @inline offset0(f::F, itr, i) where {I <: Integer, P <: Pair{I}, F <: SIMDFunction{P}} =
    f.o0 + f.f.first
@inbounds @inline offset0(f::F, i) where {F <: SIMDFunction} = f.o0 + i
@inbounds @inline offset1(f::F, i) where {F <: SIMDFunction} = f.o1 + f.o1step * (i - 1)
@inbounds @inline offset2(f::F, i) where {F <: SIMDFunction} = f.o2 + f.o2step * (i - 1)
@inbounds @inline offset0(a::C, i) where {C <: ConstraintAugmentation} = offset0(a.f, a.itr, i, a.dims)
# 4-arg form: used when dims are available (from Constraint.size or ConstraintAugmentation.dims)
@inbounds @inline offset0(f::F, itr, i, dims) where {P <: Pair, F <: SIMDFunction{P}} =
    f.o0 + f.f.first(itr[i], nothing, nothing)
@inbounds @inline offset0(f::F, itr, i, dims) where {I <: Integer, P <: Pair{I}, F <: SIMDFunction{P}} =
    f.o0 + f.f.first
@inbounds @inline offset0(f::F, itr, i, dims) where {T <: Tuple, P <: Pair{T}, F <: SIMDFunction{P}} =
    f.o0 + idxx(coord(itr, i, f.f.first), dims)
@inbounds @inline offset0(f::F, itr, i, dims) where {F <: SIMDFunction} = f.o0 + i

@inline idx(itr, I) = @inbounds itr[I]
@inline idx(itr::Base.Iterators.ProductIterator{V}, I) where {V} =
    _idx(I - 1, itr.iterators, Base.size(itr))
@inline function _idx(n, (vec1, vec...), (si1, si...))
    d, r = divrem(n, si1)
    return (vec1[r + 1], _idx(d, vec, si)...)
end
@inline _idx(n, (vec,), ::Tuple{Int}) = @inbounds vec[n + 1]

# Column-major linear index of `is` into a block at `offset`:
# `offset + 1 + Σₖ aₖ (isₖ - startₖ)` with strides `a = (1, l₁, l₁l₂, …)`, folded
# as `(is₁ + a₂is₂ + …) + base` with `base = offset + 1 - Σₖ aₖ startₖ`. Every
# constant is combined before it meets a symbolic index, so a symbolic `x[n, k, s]`
# is a few nodes with one integer leaf per stride, not a node per subtraction.
# On concrete indices it is the same integer `idxx` gives.
@inline function _lin_index(offset, is, starts, lens)
    a = _strides(lens, 1)
    base = offset + 1 - _sdot(a, starts)
    # integer axes (a fixed `k` in `x[n, k, s]`) fold into `base`; the symbolic
    # ones are summed, the first (stride 1) without a product
    acc, base = _lin_first(first(is), base)
    acc, base = _lin_rest(acc, base, Base.tail(is), Base.tail(a))
    return _lin_join(acc, base)
end
@inline _lin_index(offset, ::Tuple{}, ::Tuple{}, ::Tuple{}) = offset + 1   # `x[]`, as `idxx` gives
@inline _strides(::Tuple{}, a) = ()
@inline _strides(l::Tuple, a) = (a, _strides(Base.tail(l), a * first(l))...)
@inline _sdot(::Tuple{}, ::Tuple{}) = 0
@inline _sdot(a::Tuple, s::Tuple) = first(a) * first(s) + _sdot(Base.tail(a), Base.tail(s))
@inline _lin_first(i::Integer, base) = (nothing, base + i)
@inline _lin_first(i, base) = (i, base)
@inline _lin_rest(acc, base, ::Tuple{}, ::Tuple{}) = (acc, base)
@inline _lin_rest(acc, base, is::Tuple, a::Tuple) =
    _lin_rest(_lin_term(acc, base, first(is), first(a))..., Base.tail(is), Base.tail(a))
@inline _lin_term(acc, base, i::Integer, a) = (acc, base + a * i)
@inline _lin_term(::Nothing, base, i::Integer, a) = (nothing, base + a * i)
@inline _lin_term(::Nothing, base, i, a) = (a * i, base)
@inline _lin_term(acc, base, i, a) = (acc + a * i, base)
@inline _lin_join(::Nothing, base) = base
@inline _lin_join(acc, base) = acc + base

@inline idxx(coord, si) = _idxx(coord, si, 1) + 1
@inline _idxx(coord, si, a) = a * (coord[1] - 1) + _idxx(coord[2:end], si[2:end], a * si[1])
@inline _idxx(::Tuple{}, ::Tuple{}, a) = 0
@inline _idxx(::Tuple{}, ::Tuple, a) = 0  # partial indexing: coord exhausted before dims

@inline coord(itr, i, (f, fs...)) = (f(idx(itr, i), nothing, nothing), coord(itr, i, fs)...)
@inline coord(itr, i, ::Tuple{}) = ()

"""
    solution(result, x)

Returns the primal solution values for variable block `x` associated with `result`,
obtained by solving the model. The returned array has the same shape as `x`.

## Example
```jldoctest
julia> using ExaModels, NLPModelsIpopt

julia> c = ExaCore();

julia> c, x = add_var(c, 1:10; lvar = -1, uvar = 1);

julia> c, _ = add_obj(c, (x[i]-2)^2 for i in 1:10);

julia> m = ExaModel(c);

julia> result = ipopt(m; print_level=0);

julia> val = solution(result, x);

julia> isapprox(val, fill(1, 10), atol=sqrt(eps(Float64)), rtol=Inf)
true
```
"""
function solution(result::SolverCore.AbstractExecutionStats, x)
    o = x.offset
    len = total(x.size)
    s = size(x.size)
    return reshape(view(result.solution, (o + 1):(o + len)), s...)
end

"""
    multipliers_L(result, x)

Returns the lower-bound dual variables for variable block `x` associated with
`result`, obtained by solving the model.

`multipliers_L[i] ≥ 0` is the dual variable for the bound constraint `x[i] ≥ lvar[i]`.
A nonzero value indicates that the lower bound is active at the solution; the
magnitude measures how much the objective would improve if that bound were relaxed.

## Example
```jldoctest
julia> using ExaModels, NLPModelsIpopt

julia> c = ExaCore();

julia> c, x = add_var(c, 1:10; lvar = -1, uvar = 1);

julia> c, _ = add_obj(c, (x[i]-2)^2 for i in 1:10);

julia> m = ExaModel(c);

julia> result = ipopt(m; print_level=0);

julia> val = multipliers_L(result, x);

julia> isapprox(val, fill(0, 10), atol=sqrt(eps(Float64)), rtol=Inf)
true
```
"""
function multipliers_L(result::SolverCore.AbstractExecutionStats, x)
    o = x.offset
    len = total(x.size)
    s = size(x.size)
    return reshape(view(result.multipliers_L, (o + 1):(o + len)), s...)
end

"""
    multipliers_U(result, x)

Returns the upper-bound dual variables for variable block `x` associated with
`result`, obtained by solving the model.

`multipliers_U[i] ≥ 0` is the dual variable for the bound constraint `x[i] ≤ uvar[i]`.
A nonzero value indicates that the upper bound is active at the solution; the
magnitude measures how much the objective would improve if that bound were relaxed.

## Example
```jldoctest
julia> using ExaModels, NLPModelsIpopt

julia> c = ExaCore();

julia> c, x = add_var(c, 1:10; lvar = -1, uvar = 1);

julia> c, _ = add_obj(c, (x[i]-2)^2 for i in 1:10);

julia> m = ExaModel(c);

julia> result = ipopt(m; print_level=0);

julia> val = multipliers_U(result, x);

julia> isapprox(val, fill(2, 10), atol=sqrt(eps(Float64)), rtol=Inf)
true
```
"""
function multipliers_U(result::SolverCore.AbstractExecutionStats, x)
    o = x.offset
    len = total(x.size)
    s = size(x.size)
    return reshape(view(result.multipliers_U, (o + 1):(o + len)), s...)
end

solution(result::SolverCore.AbstractExecutionStats, x::Var) = result.solution[x.i]


"""
    multipliers(result, y)

Returns the multipliers for constraints `y` associated with `result`, obtained by solving the model.

## Example
```jldoctest
julia> using ExaModels, NLPModelsIpopt

julia> c = ExaCore();

julia> c, x = add_var(c, 1:10; lvar = -1, uvar = 1);

julia> c, _ = add_obj(c, (x[i]-2)^2 for i in 1:10);

julia> c, y = add_con(c, x[i] + x[i+1] for i=1:9; lcon = -1, ucon = (1+i for i=1:9));

julia> m = ExaModel(c);

julia> result = ipopt(m; print_level=0);

julia> val = multipliers(result, y);


julia> val[1] ≈ 0.81933930
true
```
"""
function multipliers(result::SolverCore.AbstractExecutionStats, y::Constraint)
    o = y.offset
    len = total(y.size)
    s = size(y.size)
    return reshape(view(result.multipliers, (o + 1):(o + len)), s...)
end

# A block's iterator must be an array or a range: `convert_array` moves an array to
# the backend, and kernels index it. Anything else is collected first.
_adapt_iter(itr) = collect(itr)
_adapt_iter(itr::Union{AbstractArray, AbstractRange}) = itr
# A placeholder iterable resolves at instantiation, so what to do with it can
# only be decided then. It must not `collect` an array unconditionally:
# `collect(::CuArray)` is a host Vector, which would pull a device argument back
# to the CPU.
_maybe_collect(x) = collect(x)
_maybe_collect(x::Union{AbstractArray, AbstractRange}) = x
@inline _adapt_iter(itr::AbstractArgNode) = ArgCall(_maybe_collect, (itr,))
# `for i in 1:nh, j in 1:nc` over symbolic ranges: `collect` on the product
# needs `axes`, and `axes` needs concrete lengths, so it cannot run yet.  Defer
# the collect itself — it happens at instantiation, on real ranges.
@inline _adapt_iter(itr::Base.Iterators.ProductIterator) = _adapt_prod(_anyarg(itr), itr)
@inline _adapt_prod(::Val{false}, itr) = collect(itr)
@inline _adapt_prod(::Val{true}, itr) = ArgCall(collect, (itr,))
@inline _adapt_gen(gen::Base.Generator) = Base.Generator(gen.f, _adapt_iter(gen.iter))
@inline _adapt_gen(gen::Tuple{E, I}) where {E <: AbstractNode, I} = (gen[1], _adapt_iter(gen[2]))

"""
    get_vars(core_or_model[, name])
    get_cons(core_or_model[, name])
    get_pars(core_or_model[, name])

The model's **named** blocks of that kind, as a `NamedTuple`.

Naming a block registers it (`@add_var(c, x, 10)` → `x`), and these are how you
ask what a model has rather than what you remember writing — which is the only
way to address a compiled model, whose Julia source the caller may never see.
The blocks index the solution: pair them with [`solution`](@ref),
[`multipliers`](@ref), [`multipliers_L`](@ref) / [`multipliers_U`](@ref), and
[`get_value`](@ref) / [`set_value!`](@ref) for parameters.

Note `m.vars` is a different thing — the positional storage of every block,
named or not.

## Example
```jldoctest
julia> using ExaModels

julia> c = ExaCore();

julia> c, x = add_var(c, 10; name = Val(:x));

julia> m = ExaModel(c);

julia> keys(get_vars(m))
(:x,)

julia> get_vars(m, :x) === get_vars(m).x
true
```
"""
get_vars(x::Union{ExaCore, ExaModel}) = _named_blocks(x, AbstractVariable)

@doc (@doc get_vars)
get_cons(x::Union{ExaCore, ExaModel}) = _named_blocks(x, AbstractConstraint)

@doc (@doc get_vars)
get_pars(x::Union{ExaCore, ExaModel}) = _named_blocks(x, AbstractParameter)

# `getfield` rather than `x.refs`: `getproperty` on these types resolves a name
# against `refs` itself, so going through it here would be circular for a model
# that happens to name a block `refs`.
get_vars(x::Union{ExaCore, ExaModel}, name::Symbol) =
    _named_block(x, AbstractVariable, name, "variable", get_vars)

@doc (@doc get_vars)
get_cons(x::Union{ExaCore, ExaModel}, name::Symbol) =
    _named_block(x, AbstractConstraint, name, "constraint", get_cons)

@doc (@doc get_vars)
get_pars(x::Union{ExaCore, ExaModel}, name::Symbol) =
    _named_block(x, AbstractParameter, name, "parameter", get_pars)

# One name, with an error that separates the two ways of being wrong: the
# blocks share a flat namespace, so asking `get_vars` for something that is
# really a parameter is at least as likely as a typo, and the two want
# different fixes.
# Container-generic refs access: NamedTuple in concrete mode, Vector{Pair} in
# non-concrete mode (see `_refs_storage`).  Lookup is last-write-wins either
# way; `add_refs` keeps Vector keys unique, so `findfirst` suffices there.
@inline _refs_haskey(refs::NamedTuple, name::Symbol) = hasfield(typeof(refs), name)
@inline _refs_haskey(refs::Vector{Pair{Symbol, Any}}, name::Symbol) =
    findfirst(p -> p.first === name, refs) !== nothing
@inline _refs_get(refs::NamedTuple, name::Symbol) = getfield(refs, name)
@inline function _refs_get(refs::Vector{Pair{Symbol, Any}}, name::Symbol)
    i = findfirst(p -> p.first === name, refs)
    return refs[i].second
end
@inline _refs_keys(refs::NamedTuple) = keys(refs)
@inline _refs_keys(refs::Vector{Pair{Symbol, Any}}) = Tuple(first(p) for p in refs)
@inline _refs_haskey(refs::ErasedRefs, name::Symbol) = _refs_haskey(refs.v, name)
@inline _refs_get(refs::ErasedRefs, name::Symbol) = _refs_get(refs.v, name)
@inline _refs_keys(refs::ErasedRefs) = _refs_keys(refs.v)

function _named_block(x, ::Type{K}, name::Symbol, kind::String, f) where {K}
    nt = _named_blocks(x, K)
    haskey(nt, name) && return nt[name]
    refs = getfield(x, :refs)
    if _refs_haskey(refs, name)
        other = _refs_get(refs, name)
        what = other isa AbstractVariable ? "a variable (get_vars)" :
            other isa AbstractConstraint ? "a constraint (get_cons)" :
            other isa AbstractParameter ? "a parameter (get_pars)" :
            "a $(nameof(typeof(other)))"
        throw(ArgumentError("`$name` is $what, not a $kind"))
    end
    throw(
        ArgumentError(
            "this model has no named $kind `$name`; it has $(keys(nt))" *
                (isempty(keys(nt)) ? " (none — was it added with a `name`?)" : "")
        )
    )
end

@inline _refs_isa(::Type{K}, ::K) where {K} = true
@inline _refs_isa(::Type, x) = false
@inline function _named_blocks(x::Union{ExaCore, ExaModel}, ::Type{K}) where {K}
    refs = getfield(x, :refs)
    ks = filter(k -> _refs_isa(K, _refs_get(refs, k)), _refs_keys(refs))
    return NamedTuple{ks}(map(k -> _refs_get(refs, k), ks))
end

function Base.getproperty(core::E, name::Symbol) where {E <: Union{ExaCore, ExaModel}}
    return if hasfield(E, name)
        getfield(core, name)
    elseif _refs_haskey(getfield(core, :refs), name)
        _refs_get(getfield(core, :refs), name)
    else
        getfield(core, name)
    end
end

function _split_macro_args(@nospecialize(exs))   # a tuple type per call form otherwise
    parts = Any[]
    kwargs = Expr(:parameters)
    for ex in exs
        ex isa Expr && ex.head == :parameters ?
            Base.append!(kwargs.args, ex.args) : push!(parts, ex)
    end
    return parts, kwargs
end

"""
    @add_var(core, [name,] dims...; kwargs...)

Macro interface for [`add_var`](@ref). Updates `core` in the calling scope.

- **Named** (`@add_var(core, x, dims...)`): binds `x` to the new `Variable` in the local scope
  and registers it in `core` for later retrieval as `core.x` or `model.x`.
- **Anonymous** (`@add_var(core, dims...)`): equivalent to `c, v = add_var(c, dims...)`.

Accepts the same keyword arguments as [`add_var`](@ref).

## Example
```julia
c = ExaCore()
@add_var(c, x, 10; lvar = -1, uvar = 1)  # x is now in scope; c.x also works
@add_var(c, y, 1:5)                        # y is in scope; c.y also works
```
"""
macro add_var(exs...)
    isempty(exs) && error("@add_var requires at least a core argument")
    parts, kwargs = _split_macro_args(exs)
    core = parts[1]
    xs = [_auto_const_gen(x) for x in parts[2:end]]

    if !isempty(xs) && xs[1] isa Symbol
        name = xs[1]
        args = xs[2:end]
        return quote
            local _var
            $(esc(core)), _var = add_var(
                $(esc(core)),
                $(map(esc, args)...);
                name = $(Val(name)),
                $(map(esc, kwargs.args)...),
            )
            $(esc(name)) = _var
            _var
        end
    else
        var = gensym(:var)

        return quote
            local $var
            $(esc(core)), $var = add_var(
                $(esc(core)),
                $(map(esc, xs)...);
                $(map(esc, kwargs.args)...),
            )
            $var
        end
    end
end

"""
    @add_par(core, [name,] start; kwargs...)

Macro interface for [`add_par`](@ref). Updates `core` in the calling scope.

- **Named** (`@add_par(core, θ, start)`): binds `θ` to the new `Parameter` in the local scope
  and registers it in `core` for later retrieval as `core.θ` or `model.θ`.
- **Anonymous** (`@add_par(core, start)`): equivalent to `c, p = add_par(c, start)`.

## Example
```julia
c = ExaCore()
@add_par(c, θ, ones(10))  # θ is now in scope; c.θ also works
```
"""
macro add_par(exs...)
    isempty(exs) && error("@add_par requires at least a core and start argument")
    parts, kwargs = _split_macro_args(exs)
    core = parts[1]
    xs = parts[2:end]

    if length(xs) >= 2 && xs[1] isa Symbol
        name = xs[1]
        args = xs[2:end]
        return quote
            local _par
            $(esc(core)), _par = add_par(
                $(esc(core)),
                $(map(esc, args)...);
                name = $(Val(name)),
                $(map(esc, kwargs.args)...),
            )
            $(esc(name)) = _par
            _par
        end
    else
        par = gensym(:par)
        return quote
            local $par
            $(esc(core)), $par = add_par(
                $(esc(core)),
                $(map(esc, xs)...);
                $(map(esc, kwargs.args)...),
            )
            $par
        end
    end
end

"""
    @add_obj(core, [name,] generator; kwargs...)

Macro interface for [`add_obj`](@ref). Updates `core` in the calling scope.

- **Named** (`@add_obj(core, f, generator)`): binds `f` to the new `Objective` in the local scope
  and registers it in `core` for later retrieval as `core.f` or `model.f`.
- **Anonymous** (`@add_obj(core, generator)`): equivalent to `c, o = add_obj(c, generator)`.

## Example
```julia
c = ExaCore()
@add_var(c, x, 10)
@add_obj(c, x[i]^2 for i in 1:10)
```
"""
macro add_obj(exs...)
    isempty(exs) && error("@add_obj requires at least a core and generator argument")
    parts, kwargs = _split_macro_args(exs)
    core = parts[1]
    xs = [_auto_const_gen(x) for x in parts[2:end]]

    if length(xs) >= 2 && xs[1] isa Symbol
        name = xs[1]
        args = xs[2:end]
        return quote
            local _obj
            $(esc(core)), _obj = add_obj(
                $(esc(core)),
                $(map(esc, args)...);
                name = $(Val(name)),
                $(map(esc, kwargs.args)...),
            )
            $(esc(name)) = _obj
            _obj
        end
    else
        obj = gensym(:obj)
        return quote
            local $obj
            $(esc(core)), $obj = add_obj(
                $(esc(core)),
                $(map(esc, xs)...);
                $(map(esc, kwargs.args)...),
            )
            $obj
        end
    end
end

"""
    @add_con(core, [name,] generator; kwargs...)

Macro interface for [`add_con`](@ref). Updates `core` in the calling scope.

- **Named** (`@add_con(core, g, generator)`): binds `g` to the new `Constraint` in the local scope
  and registers it in `core` for later retrieval as `core.g` or `model.g`.
- **Anonymous** (`@add_con(core, generator)`): equivalent to `c, g = add_con(c, generator)`.

Accepts the same keyword arguments as [`add_con`](@ref) (`lcon`, `ucon`, `start`, etc.).

## Example
```julia
c = ExaCore()
@add_var(c, x, 10)
@add_con(c, g, x[i] + x[i+1] for i in 1:9; lcon = -1, ucon = 1)  # g in scope; c.g also works
```
"""
macro add_con(exs...)
    isempty(exs) && error("@add_con requires at least a core and generator argument")
    parts, kwargs = _split_macro_args(exs)
    core = parts[1]
    xs = [_auto_const_gen(x) for x in parts[2:end]]

    if length(xs) >= 2 && xs[1] isa Symbol
        name = xs[1]
        args = xs[2:end]
        return quote
            local _con
            $(esc(core)), _con = add_con(
                $(esc(core)),
                $(map(esc, args)...);
                name = $(Val(name)),
                $(map(esc, kwargs.args)...),
            )
            $(esc(name)) = _con
            _con
        end
    else
        con = gensym(:con)
        return quote
            local $con
            $(esc(core)), $con = add_con(
                $(esc(core)),
                $(map(esc, xs)...);
                $(map(esc, kwargs.args)...),
            )
            $con
        end
    end
end

"""
    @add_con!(core, c1, generator; kwargs...)
    @add_con!(core, c1[idx] += expr for ...; kwargs...)

Macro interface for [`add_con!`](@ref). Updates `core` in the calling scope and returns the
new `ConstraintAugmentation`.

Two calling conventions are supported:

- **Three-argument** (`@add_con!(core, c1, idx => expr for ...)`): the constraint `c1` is
  passed explicitly and the generator yields `idx => expr` pairs.
- **Two-argument** (`@add_con!(core, c1[idx] += expr for ...)`): the constraint and index
  are embedded in the generator via `+=` syntax.  This form delegates to the function-level
  [`add_con!(core, gen)`](@ref), which extracts the target constraint automatically.

See [`add_con!`](@ref) for full semantics and usage notes.

## Example
```julia
c = ExaCore()
@add_var(c, x, 10)
@add_con(c, g, x[i] + x[i+1] for i in 1:9; lcon = -1, ucon = 1)

## Three-argument form:
aug = @add_con!(c, g, i => sin(x[i+1]) for i in 4:6)

## Two-argument form (equivalent):
aug = @add_con!(c, g[i] += sin(x[i+1]) for i in 4:6)
```
"""
macro add_con!(exs...)
    isempty(exs) && error("@add_con! requires core and generator arguments")
    parts, kwargs = _split_macro_args(exs)
    core = parts[1]

    # Oracle form: @add_con!(core, (c1,c2,...), (x,y,...), f!; kwargs...)
    # Detected by a tuple expression as the second argument.
    if length(parts) >= 4 && Meta.isexpr(parts[2], :tuple)
        cons_expr = parts[2]
        vars_expr = parts[3]
        f_expr = parts[4]
        ev = gensym(:ev)
        return quote
            local $ev
            $(esc(core)), $ev = add_eval(
                $(esc(core)),
                $(esc(cons_expr)),
                $(esc(vars_expr)),
                $(esc(f_expr));
                $(map(esc, kwargs.args)...),
            )
            $ev
        end
    end

    if length(parts) == 2
        # Two-argument form: @add_con!(core, g[idx] += expr for ...)
        # Delegate to function-level add_con!(core, gen) which extracts
        # the constraint automatically via the ConstraintSlot mechanism.
        gen_expr = _auto_const_gen(parts[2])
        con = gensym(:con)
        return quote
            local $con
            $(esc(core)), $con = add_con!(
                $(esc(core)),
                $(esc(gen_expr));
                $(map(esc, kwargs.args)...),
            )
            $con
        end
    end

    # Three-argument form: @add_con!(core, c1, idx => expr for ...)
    c1 = parts[2]
    args = [_auto_const_gen(a) for a in parts[3:end]]

    con = gensym(:con)
    return quote
        local $con
        $(esc(core)), $con = add_con!(
            $(esc(core)),
            $(esc(c1)),
            $(map(esc, args)...);
            $(map(esc, kwargs.args)...),
        )
        $con
    end
end

"""
    @add_expr!(core, v, idx => term for ...)

Macro interface for [`add_expr!`](@ref). Updates `core` in the calling scope
and evaluates to `v`.

```julia
@add_expr(c, e, x[d.i] * x[d.j] for d in elems; buffered = true)
@add_expr(c, v, b[g] for g in 1:ngroups; buffered = true)
@add_expr!(c, v, d.g => d.w * e[d.k] for d in terms)
```
"""
macro add_expr!(exs...)
    parts, kwargs = _split_macro_args(exs)
    length(parts) == 3 || error("@add_expr! requires core, expression and generator arguments")
    core = parts[1]
    v = parts[2]
    gen_expr = _auto_const_gen(parts[3])
    out = gensym(:v)
    return quote
        local $out
        $(esc(core)), $out = add_expr!(
            $(esc(core)),
            $(esc(v)),
            $(esc(gen_expr));
            $(map(esc, kwargs.args)...),
        )
        $out
    end
end

"""
    @add_expr(core, [name,] generator; kwargs...)

Macro interface for [`add_expr`](@ref). Updates `core` in the calling scope.

- **Named** (`@add_expr(core, s, generator)`): binds `s` to the new `Expression` in the local scope
  and registers it in `core` for later retrieval as `core.s` or `model.s`.
- **Anonymous** (`@add_expr(core, generator)`): equivalent to `c, s = add_expr(c, generator)`.

## Example
```julia
c = ExaCore()
@add_var(c, x, 10)
@add_expr(c, s, x[i]^2 for i in 1:10)    # s in scope; c.s also works
@add_obj(c, s[i] + s[i+1] for i in 1:9)
```
"""
macro add_expr(exs...)
    isempty(exs) && error("@add_expr requires at least a core and generator argument")
    parts, kwargs = _split_macro_args(exs)
    core = parts[1]
    xs = [_auto_const_gen(x) for x in parts[2:end]]

    if length(xs) >= 2 && xs[1] isa Symbol
        name = xs[1]
        args = xs[2:end]
        return quote
            local _sub
            $(esc(core)), _sub = add_expr(
                $(esc(core)),
                $(map(esc, args)...);
                name = $(Val(name)),
                $(map(esc, kwargs.args)...),
            )
            $(esc(name)) = _sub
            _sub
        end
    else
        sub = gensym(:sub)
        return quote
            local $sub
            $(esc(core)), $sub = add_expr(
                $(esc(core)),
                $(map(esc, xs)...);
                $(map(esc, kwargs.args)...),
            )
            $sub
        end
    end
end
