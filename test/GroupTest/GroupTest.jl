# Constraint blocks over the same iterator and variables, evaluated together (src/multi.jl):
# automatically when the model is built, or written as one generator with several outputs.
module GroupTest

using Test, ExaModels, NLPModels, LinearAlgebra, SparseArrays
import ..BACKENDS

# a ring of `N` nodes with voltages `v` and angles `a`: flows at both ends of every branch,
# added to the balances `p` and `s`, and their limits. The last branch has both ends at one node.
const N = 7
const BRANCHES = [
    (i = i, f = i, t = i % N + 1, g = 1.0 + 0.1i, b = -3.0 + 0.05i, r = 2.0) for i in 1:N
]
branches() = push!(copy(BRANCHES), (i = N + 1, f = 2, t = 2, g = 0.4, b = 0.3, r = 1.0))

function ring(c, data; joint = false)
    c, v = add_var(c, N; start = [1 + 0.01i for i in 1:N])
    c, a = add_var(c, N; start = [0.05i for i in 1:N])
    c, q = add_par(c, [0.1i for i in 1:N])
    pf(e) = e.g * v[e.f]^2 - v[e.f] * v[e.t] * (e.g * cos(a[e.f] - a[e.t]) + e.b * sin(a[e.f] - a[e.t]))
    qf(e) = -e.b * v[e.f]^2 - v[e.f] * v[e.t] * (e.g * sin(a[e.f] - a[e.t]) - e.b * cos(a[e.f] - a[e.t]))
    pt(e) = e.g * v[e.t]^2 - v[e.t] * v[e.f] * (e.g * cos(a[e.t] - a[e.f]) + e.b * sin(a[e.t] - a[e.f]))
    qt(e) = -e.b * v[e.t]^2 - v[e.t] * v[e.f] * (e.g * sin(a[e.t] - a[e.f]) - e.b * cos(a[e.t] - a[e.f]))
    c, _ = add_obj(c, v[i]^2 * a[i] for i in 1:N)
    c, p = add_con(c, q[i] * v[i]^2 for i in 1:N)
    if joint
        c, l1 = add_con(c, N + 1; lcon = -Inf)
        c, s = add_con(c, 0.3 * v[i]^2 for i in 1:N)
        c, l2 = add_con(c, N + 1; lcon = -Inf)
        c, _ = add_con!(
            c, (
                p[e.f] + pf(e), s[e.f] + qf(e), p[e.t] + pt(e), s[e.t] + qt(e),
                l1[e.i] + (pf(e)^2 + qf(e)^2 - e.r), l2[e.i] + (pt(e)^2 + qt(e)^2 - e.r),
            ) for e in data
        )
    else
        c, _ = add_con(c, pf(e)^2 + qf(e)^2 - e.r for e in data; lcon = -Inf)
        c, s = add_con(c, 0.3 * v[i]^2 for i in 1:N)
        c, _ = add_con!(c, p[e.f] + pf(e) for e in data)
        c, _ = add_con!(c, s[e.f] + qf(e) for e in data)
        c, _ = add_obj(c, sin(v[i]) - sin(v[i]) for i in 1:N)      # between the blocks of the group
        c, _ = add_con(c, pt(e)^2 + qt(e)^2 - e.r for e in data; lcon = -Inf)
        c, _ = add_con!(c, p[e.t] + pt(e) for e in data)
        c, _ = add_con!(c, s[e.t] + qt(e) for e in data)
    end
    # blocks that stay as they are: a target given per row, a family of two blocks
    c, _ = add_con(c, i => a[i]^2 * v[i] for i in 1:N)
    c, _ = add_con(c, v[i]^4 for i in 1:3)
    c, _ = add_con(c, v[i]^4 for i in 4:N)
    return c
end
function model(; backend = nothing, recipe = false, joint = false, concrete = nothing, opt...)
    data = branches()
    if recipe
        c, arg = ExaCore(; backend, concrete, nargs = Val(1))
        return ExaModel(ring(c, arg.data), (; data); prod = true, opt...)
    end
    return ExaModel(ring(ExaCore(; backend, concrete), data; joint); prod = true, opt...)
end

outputs(m) = [length(b.f.f) for b in m.cons if b isa ExaModels.MultiAugmentation]
grouped(m) = length(outputs(m))
to(m, z) = copyto!(similar(m.meta.x0, length(z)), z)
function values_of(m)
    n, k = m.meta.nvar, m.meta.ncon
    x = to(m, Array(m.meta.x0) .+ 0.1 .* sin.(1:n))
    y = to(m, cos.(1.3 .* (1:k)))
    v = to(m, sin.(0.7 .* (1:n)))
    index(nz) = (fill!(similar(x, Int, nz), 0), fill!(similar(x, Int, nz), 0))
    r, c = index(m.meta.nnzj)
    jac_structure!(m, r, c)
    i, j = index(m.meta.nnzh)
    hess_structure!(m, i, j)
    @test all(Array(i) .>= Array(j) .> 0) && all(Array(r) .> 0)      # every entry is written
    J = Matrix(sparse(Array(r), Array(c), Array(jac_coord!(m, x, similar(x, m.meta.nnzj))), k, n))
    h = hess_coord!(m, x, y, similar(x, m.meta.nnzh); obj_weight = 0.7)
    H = Matrix(Symmetric(Matrix(sparse(Array(i), Array(j), Array(h), n, n)), :L))
    @test Array(jprod_nln!(m, x, v, similar(y))) ≈ J * Array(v)
    @test Array(jtprod_nln!(m, x, y, similar(x))) ≈ J' * Array(y)
    @test Array(hprod!(m, x, y, v, similar(x); obj_weight = 0.7)) ≈ H * Array(v)
    return (; obj = obj(m, x), g = Array(grad!(m, x, similar(x))), c = Array(cons!(m, x, similar(y))), J, H)
end
same(a, b) = all(k -> isapprox(a[k], b[k]; rtol = 1.0e-12, atol = 1.0e-12), keys(a))

function runtests()
    return @testset "Constraints evaluated together" begin
        apart = model(; group_constraints = false)
        ref = values_of(apart)
        @test grouped(apart) == 0
        for backend in BACKENDS, recipe in (false, true)
            @testset "backend = $(typeof(backend)), recipe = $recipe" begin
                m = model(; backend, recipe)
                # the six outputs of a branch, and the two terms of a node in the balances
                @test sort(outputs(m)) == [2, 6]
                @test m.meta.nnzj == apart.meta.nnzj
                # per branch 4 flows with 9 and 2 limits with 10 entries become 10; per node 2 become 1
                @test m.meta.nnzh == apart.meta.nnzh - (4 * 9 + 2 * 10 - 10) * (N + 1) - N
                @test Array(m.meta.lcon) == apart.meta.lcon
                @test same(values_of(m), ref)
            end
        end
        @testset "one generator with several outputs" begin
            for backend in BACKENDS
                m = model(; backend, joint = true)
                @test sort(outputs(m)) == [2, 6]
                @test same(values_of(m), ref)
            end
        end
        # a recipe stores its blocks another way, but builds the same model
        @testset "recipe and direct build, concrete = $concrete" for concrete in (Val(false), Val(true))
            for backend in BACKENDS
                a, b = model(; backend, concrete), model(; backend, concrete, recipe = true)
                index(m) = (r = fill!(similar(m.meta.x0, Int, m.meta.nnzh), 0); c = copy(r); hess_structure!(m, r, c); (Array(r), Array(c)))
                @test index(a) == index(b)
            end
        end
        # the blocks stay separate, the type stays the same, and the entries are shared
        @testset "concrete storage" begin
            for backend in BACKENDS, recipe in (false, true)
                a = model(; backend, recipe, concrete = Val(true), group_constraints = false)
                m = model(; backend, recipe, concrete = Val(true))
                @test typeof(m) === typeof(a)
                @test grouped(m) == 0 && length(m.cons) == length(a.cons)
                @test m.meta.nnzj == a.meta.nnzj
                # ten pairs of the four variables of a branch
                @test m.meta.nnzh <= apart.meta.nnzh - (4 * 9 + 2 * 10 - 10 - 10) * (N + 1)
                @test same(values_of(m), ref) && same(values_of(a), ref)
            end
            c = ring(ExaCore(; concrete = Val(true)), branches())
            @test (@inferred ExaModel(c)) isa ExaModel
            # two segments of one family, which one kernel evaluates, never share an entry
            c = ExaCore(; concrete = Val(true))
            c, x = add_var(c, 9; start = 0.3)
            c, _ = add_con(c, x[i]^3 for i in 1:4)
            c, _ = add_con(c, x[i]^3 for i in 1:4)
            @test length(c.cons) == 1
            @test ExaModel(c).meta.nnzh == 8
            c, _ = add_con(c, x[i]^4 * 2 for i in 1:4)
            @test ExaModel(c).meta.nnzh == 8
            # as many blocks as are walked by a loop
            c = ExaCore(; concrete = Val(true))
            c, x = add_var(c, 9; start = 0.3)
            c, k = add_con(c, 40, 4)
            for j in 1:40
                c, _ = add_con!(c, k[j, i] + x[i]^2 * x[i + j % 2] for i in 1:4)
            end
            m, a = ExaModel(c), ExaModel(c; group_constraints = false)
            @test m.meta.nnzh < a.meta.nnzh ÷ 10
            @test same(values_of(ExaModel(c; prod = true)), values_of(ExaModel(c; prod = true, group_constraints = false)))
        end
        @testset "left as it is" begin
            # other data of the same type
            c = ExaCore()
            c, x = add_var(c, 9)
            c, _ = add_con(c, x[i]^2 * x[i + 1] for i in [1, 2, 3])
            c, _ = add_con(c, x[i + 1]^2 * x[i] for i in [1, 2, 4])
            @test grouped(ExaModel(c)) == 0
            # nothing in common
            c = ExaCore()
            c, x = add_var(c, 9)
            c, _ = add_con(c, x[i]^2 for i in 1:4)
            c, _ = add_con(c, x[i + 5]^2 * 3 for i in 1:4)
            @test grouped(ExaModel(c)) == 0
        end
    end
end

end
