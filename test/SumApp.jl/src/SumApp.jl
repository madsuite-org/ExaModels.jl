module SumApp

using ExaModels, NLPModelsIpoptLite

# Sums at a linear position, which are split into blocks of their own when the constraint
# or objective is added. The split is dispatch on the tree's type, and must stay inferable
# for `juliac --trim=safe`: two sums in one row (one with a factor, one divided), a sum in
# the objective, and a sum under a nonlinear function, which is kept in its expression.
#
#   min  Σ (x[i] - 1)^2 + Σ_j x[i+j]^2 / 10
#   s.t. x[i] - 2 Σ_j sin(x[i+j]) x[i] - (Σ_j x[j]) / 2 = 0,   i = 1:6
#        exp(Σ_j x[i+j] / 10) <= 3,                            i = 1:6
function _build_sum_model()
    c = ExaCore(concrete = Val(true))
    @add_var(c, x, 10; lvar = -2.0, uvar = 2.0, start = 0.5)
    @add_obj(c, (x[i] - 1)^2 + sum(x[i + j]^2 for j in 1:4) / 10 for i in 1:6)
    @add_con(c, x[i] - 2 * sum(sin(x[i + j]) * x[i] for j in 1:4) - sum(x[j] for j in 1:3) / 2 for i in 1:6)
    @add_con(c, exp(sum(x[i + j] for j in 1:2) / 10) for i in 1:6; lcon = -Inf, ucon = 3.0)
    return ExaModel(c)
end

function (@main)(ARGS)
    m = _build_sum_model()
    println(Core.stdout, "constraint blocks : ", length(m.cons))
    result = ipopt(m; print_level = 5)
    println(Core.stdout, "Ipopt status : ", result.status)
    return result.status == 0 ? 0 : 1
end

end # module SumApp
