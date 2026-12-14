module UtilsTest

using Test
import ExaModels, NLPModelsIpopt, MultiFloats, DoubleFloats
import ..NLPTest: _exa_luksan_vlcek_model
import ..BACKENDS

UTIL_MODELS = [ExaModels.TimedNLPModel, ExaModels.CompressedNLPModel]

FIELDS = [:solution, :multipliers, :multipliers_L, :multipliers_U, :objective]

# Test struct for replace_float_64_by_32 coverage
struct _RFTestBus{T}
    id::Int
    vmax::T
    vmin::T
    name::Symbol
end

struct _RFTestNetwork{T}
    baseMVA::T
    bus::Vector{_RFTestBus{T}}
    coefs::NTuple{3, T}
end

# Float64-free nested isbits index structs (the shape of the NLPTest luksan_struct
# iterator): these must pass through replace_float_64_by_32 unchanged, also
# when broadcast over an array.
struct _RFTestI2
    i::Tuple{Int, Int}
end
struct _RFTestI1
    i::_RFTestI2
end

# whether an index tree still holds a product of two integers
_intprod(n::ExaModels.Node2{typeof(*), I1, I2}) where {I1 <: Integer, I2 <: Integer} = true
_intprod(n::ExaModels.Node2) = _intprod(n.inner1) || _intprod(n.inner2)
_intprod(n::ExaModels.Node1) = _intprod(n.inner)
_intprod(::Any) = false

# A host backend that behaves like Metal for number types: no Float64. Float64 data of a
# core become the core's element type; without a core, Float64 becomes Float32.
struct _NoF64Backend end
ExaModels.convert_array(v, ::_NoF64Backend) = ExaModels.replace_float_64_by_32.(v)
ExaModels.convert_array(v, ::_NoF64Backend, ::Type{T}) where {T <: AbstractFloat} =
    (x -> ExaModels.replace_float64(x, T)).(v)
ExaModels.default_T(::_NoF64Backend) = Float32
# Like Metal, it cannot convert a generator's Float64 values to a double-word type on
# the device: the "device" function refuses, so only host evaluation succeeds.
ExaModels.host_generator(::_NoF64Backend, ::Type{T}) where {T} = T !== Float32
ExaModels.convert_function(f, ::_NoF64Backend, ::Type{T}) where {T <: MultiFloats.MultiFloat} =
    (args...) -> error("Float64 to $T on the device")
ExaModels.convert_function(f, ::_NoF64Backend, ::Type{T}) where {T <: DoubleFloats.GPUDouble32} =
    (args...) -> error("Float64 to $T on the device")

# Float64 data in every form: start values, bounds as scalars, vectors and a
# generator, parameters, iterator data, literals (including a non-integer power),
# a merged family, an oracle.
function _no_f64_model(T; backend = _NoF64Backend())
    c = ExaModels.ExaCore(T; backend)
    data = [(i, 0.5 * i, i / 3) for i in 1:5]
    c, x = ExaModels.add_var(c, 5; start = [0.1, 0.2, 0.3, 0.4, 0.5], lvar = -1.0, uvar = (2.0 * i for i in 1:5))
    c, p = ExaModels.add_par(c, [1.0, 2.0, 3.0, 4.0, 5.0])
    c, _ = ExaModels.add_obj(c, 1.5 * x[d[1]]^2 * p[d[1]] + d[2] + 0.25 * x[d[1]]^2.5 for d in data)
    c, _ = ExaModels.add_con(c, x[d[1]] * d[2] + d[3] for d in data; lcon = 0.5, ucon = [1.0, 2.0, 3.0, 4.0, 5.0])
    c, _ = ExaModels.add_con(c, x[d[1]] * d[3] + 2.0 for d in data)   # joins the family above
    oracle = ExaModels.VectorNonlinearOracle(
        nvar = 5, ncon = 1, nnzj = 2, nnzh = 0, jac_rows = [1, 1], jac_cols = [3, 4],
        lcon = [0.0], ucon = [0.0], adapt = Val(true),
        f! = (cv, xv) -> (cv[1] = xv[3] - xv[4]; nothing),
        jac! = (vv, xv) -> (vv[1] = 1; vv[2] = -1; nothing),
    )
    c = ExaModels.constraint(c, oracle)
    return ExaModels.ExaModel(c)
end

# The floating-point types stored anywhere in `x`: scalars, array eltypes, fields.
# A double-word value is one leaf of its own type, not its words.
function _float_types(x, acc = Set{Any}(), seen = IdDict{Any, Nothing}())
    (x isa Type || x isa Module) && return acc
    x isa AbstractFloat && return push!(acc, typeof(x))
    if !isbitstype(typeof(x))
        haskey(seen, x) && return acc
        seen[x] = nothing
    end
    if x isa AbstractArray
        E = eltype(x)
        E <: AbstractFloat && E !== Union{} ? push!(acc, E) : foreach(y -> _float_types(y, acc, seen), x)
    else
        for i in 1:fieldcount(typeof(x))
            isdefined(x, i) && _float_types(getfield(x, i), acc, seen)
        end
    end
    return acc
end

function _bounds_core(backend = nothing)
    c = ExaModels.ExaCore(; backend)
    # x1 lower-bounded, x2 upper-bounded, x3 free, x4 fixed
    c, x = ExaModels.add_var(
        c, 4; lvar = [0.0, -Inf, -Inf, 1.0], uvar = [Inf, 2.0, Inf, 1.0],
        start = [0.5, 0.5, 0.5, 1.0],
    )
    c, _ = ExaModels.add_obj(c, (x[i] - 0.5)^2 for i in 1:4)
    c, _ = ExaModels.add_con(c, x[1] + x[2]; lcon = 1.0, ucon = 1.0)   # equality
    c, _ = ExaModels.add_con(c, x[1] - x[3]; lcon = -1.0, ucon = Inf)  # lower
    c, _ = ExaModels.add_con(c, x[2] + x[3]; lcon = -Inf, ucon = 3.0)  # upper
    return c
end

function _bounds_oracle_core()
    c = _bounds_core()
    o = ExaModels.VectorNonlinearOracle(
        nvar = 4, ncon = 1, nnzj = 1, nnzh = 0,
        jac_rows = [1], jac_cols = [3],
        lcon = [0.0], ucon = [0.0],
        f! = (cv, xv) -> (cv[1] = xv[3]; nothing),
        jac! = (vv, xv) -> (vv[1] = 1.0; nothing),
    )
    return ExaModels.constraint(c, o)
end

function test_bounds_analysis()
    return @testset "bounds analysis keywords" begin
        for (name, core, jfix) in (
                ("simd", _bounds_core, [1]),
                ("oracle", _bounds_oracle_core, [1, 4]),
            )
            @testset "$name" begin
                # default: the index sets are computed, as before
                m = ExaModels.ExaModel(core())
                @test m.meta.ifix == [4]
                @test m.meta.ilow == [1]
                @test m.meta.iupp == [2]
                @test m.meta.ifree == [3]
                @test m.meta.jfix == jfix
                @test m.meta.jlow == [2]
                @test m.meta.jupp == [3]
                @test m.meta.variable_bounds_analysis
                @test m.meta.constraint_bounds_analysis

                m0 = ExaModels.ExaModel(
                    core(); variable_bounds_analysis = false,
                    constraint_bounds_analysis = false,
                )
                @test !m0.meta.variable_bounds_analysis
                @test !m0.meta.constraint_bounds_analysis
                @test isempty(m0.meta.ifix) && isempty(m0.meta.ifree)
                @test isempty(m0.meta.jfix) && isempty(m0.meta.jlow)
                # the predicates fall back to reading the bounds
                @test ExaModels.NLPModels.has_bounds(m0)
                @test ExaModels.NLPModels.has_equalities(m0)
                @test ExaModels.NLPModels.has_inequalities(m0)

                # each keyword controls only its own sets
                mv = ExaModels.ExaModel(core(); variable_bounds_analysis = false)
                @test isempty(mv.meta.ifix)
                @test mv.meta.jfix == jfix
                mc = ExaModels.ExaModel(core(); constraint_bounds_analysis = false)
                @test mc.meta.ifix == [4]
                @test isempty(mc.meta.jfix)

                if name == "simd"
                    r = NLPModelsIpopt.ipopt(m; print_level = 0)
                    r0 = NLPModelsIpopt.ipopt(m0; print_level = 0)
                    @test r0.solution ≈ r.solution atol = 1.0e-8
                end
            end
        end
        # on each backend, including devices: the sets are computed on request and skipped
        # otherwise, and `has_bounds` still answers from the bounds
        for backend in BACKENDS
            @testset "backend $backend" begin
                m = ExaModels.ExaModel(_bounds_core(backend))
                @test m.meta.ifix == [4]
                @test m.meta.jfix == [1]
                m0 = ExaModels.ExaModel(
                    _bounds_core(backend); variable_bounds_analysis = false,
                    constraint_bounds_analysis = false,
                )
                @test isempty(m0.meta.ifix) && isempty(m0.meta.jfix)
                @test ExaModels.NLPModels.has_bounds(m0)
            end
        end
    end
end

function runtests()
    test_bounds_analysis()
    return @testset "Utils tests" begin
        @testset "multi-dimensional index" begin
            for (sz, is) in [
                    ((3, 4, 5), (2, 3, 4)), ((2:4, 0:3), (3, 1)), ((5,), (4,)),
                    ((1:2, 3:5, -1:1), (2, 4, 0)),
                ]
                st = ExaModels._start.(sz)
                ln = ExaModels._length.(sz)
                @test ExaModels._lin_index(7, is, st, ln) == 7 + ExaModels.idxx(is .- (st .- 1), ln)
            end
            @test ExaModels._lin_index(7, (), (), ()) == 7 + ExaModels.idxx((), ())
            # an integer axis among symbolic ones folds into the constant: no
            # product of two integers is left in the index tree
            d = ExaModels.DataSource()
            ix = ExaModels._lin_index(5, (d[1], 2, d[2]), (2, 0, 1), (3, 3, 3))
            @test !_intprod(ix)
            c = ExaModels.ExaCore()
            c, z = ExaModels.add_var(c, 3; start = 0.3)
            c, x = ExaModels.add_var(c, 2:4, 0:2, 3; start = ((0.1 * (i + 2j + 5k)) for i in 2:4, j in 0:2, k in 1:3))
            c, p = ExaModels.add_par(c, [Float64(i + 10j) for i in 1:2, j in 1:3])
            c, _ = ExaModels.add_con(c, x[i, j, k]^2 * p[2, k] + z[k] + x[i, 1, k] for i in 2:4, j in 0:2, k in 1:3)
            m = ExaModels.ExaModel(c)
            x0 = m.meta.x0
            X = reshape(x0[4:end], 3, 3, 3)
            @test ExaModels.NLPModels.cons(m, x0) ≈
                vec([X[i - 1, j + 1, k]^2 * (2.0 + 10k) + x0[k] + X[i - 1, 2, k] for i in 2:4, j in 0:2, k in 1:3])
        end
        m, ~ = _exa_luksan_vlcek_model(nothing, 3)

        result = NLPModelsIpopt.ipopt(m; print_level = 0)

        for util_model in UTIL_MODELS
            util_result = NLPModelsIpopt.ipopt(util_model(m); print_level = 0)

            @testset "$util_model" begin
                for field in FIELDS
                    @testset "$field" begin
                        @test getfield(util_result, field) ≈ getfield(result, field) atol =
                            1.0e-6
                    end
                end
            end
        end

        @testset "WrapperNLPModel returns its own type" begin
            # a solver asserts that the objective has the model's type (MadNLP 0.12)
            c = ExaModels.ExaCore(Float32)
            c, x = ExaModels.add_var(c, 2; start = 1.0)
            c, _ = ExaModels.add_obj(c, x[i]^2 for i in 1:2)
            w = ExaModels.WrapperNLPModel(ExaModels.ExaModel(c))
            @test eltype(w.meta.x0) === Float64
            o = ExaModels.NLPModels.obj(w, [1.0, 2.0])
            @test o isa Float64 && o == 5.0
        end

        @testset "Explicit element types on a backend without Float64" begin
            B = _NoF64Backend()
            # without a requested double-word type nothing changes: Float64 is stored as Float32
            @test eltype(ExaModels.ExaCore(Float64; backend = B).x0) === Float32
            @test eltype(ExaModels.ExaCore(; backend = B).x0) === Float32
            @test eltype(ExaModels.convert_array([1.0, 2.0], B)) === Float32
            @test ExaModels.convert_array([1, 2], B, Float32) == [1, 2]
            # MultiFloats' Float32x2 has a constructor from Float64 (and no conversion to it);
            # DoubleFloats' GPUDouble32 the opposite until DoubleFloats adds one, so its tests
            # run once `GPUDouble32(::Float64)` exists
            G = DoubleFloats.GPUDouble32
            types = Any[Float32, MultiFloats.Float32x2]
            hasmethod(G, Tuple{Float64}) ? push!(types, G) : @test_broken hasmethod(G, Tuple{Float64})
            @testset "$S core" for S in types
                # NaN as the atanh/acoth guards build it in kernels, without a Float64
                @test isnan(zero(S) / zero(S))
                c = ExaModels.ExaCore(S; backend = B)
                c, _ = ExaModels.add_var(c, 4; start = (isodd(i) ? -1.2 : 1.0 for i in 1:4), lvar = (-2.0 for i in 1:4))
                @test eltype(c.x0) === S && c.x0 == S.([-1.2, 1.0, -1.2, 1.0])
                @test c.lvar == fill(S(-2.0), 4)
                m = _no_f64_model(S)
                @test eltype(m.meta.x0) === S
                # the oracle keeps the vectors it was built with; everything else is `S`
                types_m = _float_types(m, Set{Any}(), IdDict{Any, Nothing}(o => nothing for o in getfield(m, :oracles)))
                @test types_m == Set([S])
                m64 = _no_f64_model(Float64; backend = nothing)
                x = [0.3, 0.7, 1.1, 0.9, 0.5]
                @test isapprox(Float64(BigFloat(ExaModels.NLPModels.obj(m, S.(x)))), ExaModels.NLPModels.obj(m64, x);
                               rtol = S === Float32 ? 1.0e-5 : 1.0e-13)
            end
        end

        @testset "replace_float_64_by_32" begin
            # Scalar leaf
            @test ExaModels.replace_float_64_by_32(1.5) === 1.5f0
            @test ExaModels.replace_float_64_by_32(1.5f0) === 1.5f0
            @test ExaModels.replace_float_64_by_32(3) === 3
            @test ExaModels.replace_float_64_by_32(:foo) === :foo

            # Tuple / NamedTuple recursion
            @test ExaModels.replace_float_64_by_32((1.0, 2, "x")) === (1.0f0, 2, "x")
            @test ExaModels.replace_float_64_by_32((a = 1.0, b = 2)) === (a = 1.0f0, b = 2)

            # Array of Float64
            @test ExaModels.replace_float_64_by_32([1.0, 2.0]) == Float32[1.0, 2.0]
            @test eltype(ExaModels.replace_float_64_by_32([1.0, 2.0])) === Float32

            # Mixed-eltype array routed elementwise
            arr = Any[1.0, 2]
            out = ExaModels.replace_float_64_by_32(arr)
            @test out[1] === 1.0f0 && out[2] === 2

            # Parametric struct rebuild
            b = _RFTestBus{Float64}(1, 1.1, 0.9, :b1)
            b32 = ExaModels.replace_float_64_by_32(b)
            @test b32 isa _RFTestBus{Float32}
            @test b32.id === 1
            @test b32.vmax === 1.1f0
            @test b32.name === :b1

            # Nested struct + array field
            net = _RFTestNetwork(
                100.0,
                [
                    _RFTestBus{Float64}(1, 1.1, 0.9, :b1),
                    _RFTestBus{Float64}(2, 1.2, 0.8, :b2),
                ],
                (0.1, 0.2, 0.3)
            )
            net32 = ExaModels.replace_float_64_by_32(net)
            @test net32 isa _RFTestNetwork{Float32}
            @test net32.baseMVA === 100.0f0
            @test eltype(net32.bus) === _RFTestBus{Float32}
            @test net32.coefs === (0.1f0, 0.2f0, 0.3f0)

            # Identity on type with no Float64 anywhere
            @test ExaModels.replace_float_64_by_32((1, 2, 3)) === (1, 2, 3)

            # Nested isbits structs without Float64: returned as they are, element
            # by element, whether the array method or a broadcast is used. On
            # Julia 1.13.2 the broadcast of the struct rebuild returned corrupt
            # elements for exactly this shape (the luksan_struct iterator), which
            # the Float64-free short-circuit now avoids.
            idx = [_RFTestI1(_RFTestI2((i, j))) for i in 1:3, j in 1:2]
            @test ExaModels._contains_float64(_RFTestI1) === false
            @test ExaModels._contains_float64(_RFTestBus{Float64}) === true
            @test ExaModels._contains_float64(_RFTestBus{Float32}) === false
            @test ExaModels.replace_float_64_by_32(idx) === idx
            @test ExaModels.replace_float_64_by_32.(idx) == idx
            @test all(ExaModels.replace_float_64_by_32(x) === x for x in idx)
            sl = idx[1:(end - 1), :]
            @test ExaModels.replace_float_64_by_32(sl) == sl
            @test ExaModels.replace_float_64_by_32.(sl)[1] === _RFTestI1(_RFTestI2((1, 1)))
        end

        # The register macros must not assume `ExaModels` or its names are in
        # scope at the call site.
        @testset "register macro hygiene" begin
            m = Module(:RegisterHygiene)
            Core.eval(m, :(import ExaModels as EM))
            Core.eval(
                m, quote
                    f(x) = exp(x)
                    g(x, y) = x * y
                    EM.@register_univariate(f, f, f)
                    EM.@register_bivariate(g, (x, y) -> y, (x, y) -> x, (x, y) -> zero(x), (x, y) -> one(x), (x, y) -> zero(x))
                end
            )
            @test !isdefined(m, :ExaModels)
            # the methods were just defined, so build and evaluate in the latest world
            obj, grad = Base.invokelatest() do
                c = ExaModels.ExaCore()
                c, x = ExaModels.add_var(c, 2; start = [0.5, 2.0])
                c, _ = ExaModels.add_obj(c, m.f(x[1]) + m.g(x[1], x[2]) for _ in 1:1)
                nlp = ExaModels.ExaModel(c)
                x0 = [0.5, 2.0]
                ExaModels.NLPModels.obj(nlp, x0), ExaModels.NLPModels.grad(nlp, x0)
            end
            @test obj ≈ exp(0.5) + 1.0
            @test grad ≈ [exp(0.5) + 2.0, 0.5]
        end
    end
end

end
