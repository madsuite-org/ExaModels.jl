module LinearSumTest

# `@add_con` and `@add_obj` split a sum that the row depends on linearly out of the
# expression, into a block of its own over (row, term) pairs, in both storage modes. The
# reference is the function API with a plain `sum`, which folds into `+` nodes and is
# never split.

using Test, ExaModels, NLPModels, SparseArrays
import ..BACKENDS

const N, M = 7, 5

function matrices(m)
    x = m.meta.x0
    y = fill!(similar(x, m.meta.ncon), eltype(x)(0.5))
    jr, jc = Array.(jac_structure!(m, similar(x, Int, m.meta.nnzj), similar(x, Int, m.meta.nnzj)))
    hr, hc = Array.(hess_structure!(m, similar(x, Int, m.meta.nnzh), similar(x, Int, m.meta.nnzh)))
    J = sparse(jr, jc, Array(jac_coord!(m, x, similar(x, m.meta.nnzj))), m.meta.ncon, m.meta.nvar)
    H = sparse(hr, hc, Array(hess_coord!(m, x, y, similar(x, m.meta.nnzh))), m.meta.nvar, m.meta.nvar)
    return obj(m, x), Array(grad!(m, x, similar(x))), Array(cons!(m, x, similar(x, m.meta.ncon))), J, H,
        Array(m.meta.lcon), Array(m.meta.ucon)
end

coefficients(T) = T[0.3, -1.2, 0.7, 2.0, 0.1]
rows(T) = [(i = i, a = T(0.5i)) for i in 1:N]

function reference(backend)
    T = ExaModels.default_T(backend)
    coef, data = coefficients(T), rows(T)
    two, invfact = T(2), T[1 / factorial(j) for j in 1:M]
    c = ExaCore(T; backend)
    c, x = add_var(c, N + M; start = T[0.1 + 0.01i for i in 1:(N + M)])
    c, p = add_par(c, T[1.5, 2.5])
    c, _ = add_obj(c, x[i]^2 - 2 * sum(sin(x[i + j]) + p[1] * x[j] for j in 1:M) for i in 1:N)
    c, _ = add_con(
        c, x[i] + sum(sin(x[i + j]) * x[i] for j in 1:M) - 1 - sum(x[j]^2 for j in 1:3) / two for i in 2:N;
        lcon = -1.0, ucon = 2.0,
    )
    c, _ = add_con(c, d.a * x[d.i] - sum(coef[j] * x[d.i + j]^j * invfact[j] for j in 1:M) for d in data)
    c, _ = add_obj(c, sum(sum(x[i] * x[j + k] for k in 1:2) for j in 1:3) for i in 1:N)
    c, _ = add_con(c, sum(x[i + j] * x[l] for j in 1:2) for i in 1:3, l in 1:2)
    c, _ = add_con(c, exp(sum(x[i + j] for j in 1:2)) for i in 1:4)
    return ExaModel(c)
end

function build(backend, concrete)
    T = ExaModels.default_T(backend)
    coef, data = coefficients(T), rows(T)
    two, invfact = T(2), T[1 / factorial(j) for j in 1:M]
    c = ExaCore(T; backend, concrete)
    @add_var(c, x, N + M; start = T[0.1 + 0.01i for i in 1:(N + M)])
    @add_par(c, p, T[1.5, 2.5])
    # a factor outside, a sign, and a sum of two terms inside the sum
    @add_obj(c, x[i]^2 - 2 * sum(sin(x[i + j]) + p[1] * x[j] for j in 1:M) for i in 1:N)
    # two sums in one row, one divided; bounds on the row
    @add_con(
        c, g, x[i] + sum(sin(x[i + j]) * x[i] for j in 1:M) - 1 - sum(x[j]^2 for j in 1:3) / two for i in 2:N;
        lcon = -1.0, ucon = 2.0,
    )
    # the sum's variable used as a plain number: an exponent, and an index into two arrays.
    # Divisors and coefficients have the model's element type: an `Int` divisor gives a
    # `Float64` derivative, which a `Float32`-only device (Metal) cannot compile. And nothing
    # here is beyond inference on Julia 1.10: a term of unknown type is not split.
    @add_con(c, h, d.a * x[d.i] - sum(coef[j] * x[d.i + j]^j * invfact[j] for j in 1:M) for d in data)
    # every part of the body under a sum, a nested sum, a two-dimensional row iterator
    @add_obj(c, o, sum(sum(x[i] * x[j + k] for k in 1:2) for j in 1:3) for i in 1:N)
    @add_con(c, sum(x[i + j] * x[l] for j in 1:2) for i in 1:3, l in 1:2)
    # a sum under a nonlinear function stays in its expression
    @add_con(c, exp(sum(x[i + j] for j in 1:2)) for i in 1:4)
    return ExaModel(c), c, g, h, o
end

# one constraint and one objective whose sums have `K` terms
function sized(backend, K)
    T = ExaModels.default_T(backend)
    c = ExaCore(T; backend)
    @add_var(c, x, N + K; start = T(0.2))
    @add_obj(c, x[i]^2 + sum(x[i + j]^2 for j in 1:K) for i in 1:N)
    @add_con(c, x[i] - sum(sin(x[i + j]) * x[i] for j in 1:K) for i in 1:N)
    return ExaModel(c)
end

# the same sum built with `exa_sum` in the function API
function with_exa_sum(backend, concrete)
    T = ExaModels.default_T(backend)
    c = ExaCore(T; backend, concrete)
    c, x = add_var(c, N + M; start = T[0.1 + 0.01i for i in 1:(N + M)])
    v = Val(1:M)
    c, _ = add_con(c, x[i] - 3 * exa_sum(j -> sin(x[i + j]) * x[i], v) for i in 1:N)
    return ExaModel(c), c
end

# A core that takes an argument: the rows, a variable's size, another's offset and a
# coefficient all wait for it, and so do the (row, term) rows of the sums.
function recipe(backend, concrete)
    T = ExaModels.default_T(backend)
    c, arg = ExaCore(T; backend, concrete, nargs = Val(1))
    n = length(arg.data)
    h = 1 / (n + 1)
    @add_var(c, u, n; start = T(0.3))
    @add_var(c, x, n + M; start = T(0.2))
    @add_obj(c, x[d.i]^2 + h * sum(x[d.i + j]^2 for j in 1:M) for d in arg.data)
    @add_con(
        c, g, u[d.i] + x[d.i] - 2 * sum(sin(x[d.i + j]) * x[d.i] for j in 1:M) - h * sum(x[j] * u[d.i] for j in 1:3)
            for d in arg.data; lcon = -1.0, ucon = 2.0,
    )
    @add_con(c, exp(sum(x[d.i + j] for j in 1:2)) - u[d.i] for d in arg.data)
    return c
end
# the model that recipe gives for `n` rows, built directly and without splitting
function recipe_reference(backend, n)
    T = ExaModels.default_T(backend)
    h = T(1 / (n + 1))
    c = ExaCore(T; backend)
    c, u = add_var(c, n; start = T(0.3))
    c, x = add_var(c, n + M; start = T(0.2))
    c, _ = add_obj(c, x[i]^2 + h * sum(x[i + j]^2 for j in 1:M) for i in 1:n)
    c, _ = add_con(
        c, u[i] + x[i] - 2 * sum(sin(x[i + j]) * x[i] for j in 1:M) - h * sum(x[j] * u[i] for j in 1:3) for i in 1:n;
        lcon = -1.0, ucon = 2.0,
    )
    c, _ = add_con(c, exp(sum(x[i + j] for j in 1:2)) - u[i] for i in 1:n)
    return ExaModel(c)
end

blocks(c, field) = collect(Any, getfield(c, field))
# how many blocks still hold a sum in their tree (read from the tree's type: the printed
# form of a type hides it once PrettyPrintTest has enabled short type printing)
tree(b) = (t = b.f.f; t isa Pair ? t.second : t)
sums(bs) = count(b -> ExaModels._has_sum(typeof(tree(b))), bs)

function runtests()
    @testset "Sums at a linear position ($(repr(backend)), concrete = $concrete)" for backend in BACKENDS,
            concrete in (Val(false), Val(true))

        T = ExaModels.default_T(backend)
        tol = T === Float64 ? 1.0e-10 : 1.0e-3
        r = reference(backend)
        m, c, g, h, o = build(backend, concrete)
        @test all(isapprox(a, b; atol = tol, rtol = tol) for (a, b) in zip(matrices(r), matrices(m)))
        # the reference keeps every sum in its expression: one block per call
        @test length(r.cons) == 4
        # here the sums are blocks of their own, and only the one under `exp` is left in a tree
        @test length(blocks(c, :cons)) == 8 && length(blocks(c, :obj)) > 2
        @test sums(blocks(c, :cons)) == 1 && sums(blocks(c, :obj)) == 0
        # the handles are the rows' own blocks
        @test g isa ExaModels.Constraint && c.g === g
        @test h isa ExaModels.Constraint && c.h === h
        @test o isa ExaModels.Objective && c.o === o
        @test length(g.itr) == N - 1

        @testset "a core that takes an argument" begin
            c = recipe(backend, concrete)
            # the split is decided when the block is added: the constraint, its two sums,
            # and the constraint whose sum is under `exp`
            @test length(blocks(c, :cons)) == 4 && length(blocks(c, :obj)) == 2
            for n in (4, 9)
                m = ExaModel(c, (data = [(i = i,) for i in 1:n],))
                @test all(
                    isapprox(a, b; atol = tol, rtol = tol) for (a, b) in zip(matrices(recipe_reference(backend, n)), matrices(m))
                )
                @test sums(blocks(m, :cons)) == 1 && sums(blocks(m, :objs)) == 0
            end
        end

        @testset "exa_sum in the function API" begin
            me, ce = with_exa_sum(backend, concrete)
            @test length(blocks(ce, :cons)) == 2 && sums(blocks(ce, :cons)) == 0
            x0 = Array(me.meta.x0)
            @test Array(cons!(me, me.meta.x0, similar(me.meta.x0, N))) ≈
                [x0[i] - 3 * sum(sin(x0[i + j]) * x0[i] for j in 1:M) for i in 1:N] rtol = tol
        end
    end

    return @testset "the number of terms is in no type ($(repr(backend)))" for backend in BACKENDS
        # Models in dynamic storage that differ only in the number of terms have one type,
        # so the second compiles nothing that the first did not.
        T = ExaModels.default_T(backend)
        tol = T === Float64 ? 1.0e-10 : 1.0e-3
        m3, m40 = sized(backend, 3), sized(backend, 40)
        @test typeof(m3) === typeof(m40)
        x40 = Array(m40.meta.x0)
        @test Array(cons!(m40, m40.meta.x0, similar(m40.meta.x0, N))) ≈
            [x40[i] - sum(sin(x40[i + j]) * x40[i] for j in 1:40) for i in 1:N] rtol = tol
        @test obj(m40, m40.meta.x0) ≈ sum(x40[i]^2 + sum(x40[i + j]^2 for j in 1:40) for i in 1:N) rtol = tol
    end
end

end # module
