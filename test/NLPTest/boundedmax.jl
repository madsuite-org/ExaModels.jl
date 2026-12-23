# A maximization with an active lower bound (`x[3]`), an active upper bound
# (`x[2]`) and an active constraint, so that the sign of every multiplier is
# compared.

function _exa_boundedmax_model(backend, n)
    c = ExaCore(; minimize = false, backend = backend, concrete = Val(true))
    @add_var(c, x, 3; lvar = [0.0, 0.0, 0.0], uvar = [1.0, 0.5, 1.0], start = [0.3, 0.2, 0.5])
    @add_con(c, s, x[1] + x[2]; lcon = -Inf, ucon = 1.2)
    @add_obj(c, x[1]^2 + 3 * x[2] - 2 * x[3])
    return ExaModel(c; prod = true), (x,), (s,)
end

function _jump_boundedmax_model(backend, n)
    model = Model()
    @variable(model, 0 <= x[i = 1:3] <= [1.0, 0.5, 1.0][i], start = [0.3, 0.2, 0.5][i])
    @constraint(model, s, x[1] + x[2] <= 1.2)
    @objective(model, Max, x[1]^2 + 3 * x[2] - 2 * x[3])
    return model, (x,), ([s],)
end
