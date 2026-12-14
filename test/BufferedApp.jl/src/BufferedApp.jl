module BufferedApp

using ExaModels, NLPModelsIpoptLite

# Two buffered subexpressions of different types, the second reading the first. The
# structure builders visit stages of mixed types, which must stay inferable for
# `juliac --trim=safe`.
#
#   min  Σ exp(t[i] / 100) t[i] + cos(x[i])
#   s.t. t[i] + x[i+2]^2 = 0,  i = 1:8
#   s[i] = x[i]^2 + sin(x[i+1]),  t[i] = s[i] s[i+1] + x[i]
function _build_buffered_model()
    c = ExaCore(concrete = Val(true))
    c, x = add_var(c, 10; lvar = -2.0, uvar = 2.0, start = 0.5)
    c, s = add_expr(c, (x[i]^2 + sin(x[i + 1]) for i in 1:9); buffered = Val(true))
    c, t = add_expr(c, (s[i] * s[i + 1] + x[i] for i in 1:8); buffered = Val(true))
    c, _ = add_obj(c, (exp(t[i] / 100.0) * t[i] + cos(x[i]) for i in 1:8))
    c, _ = add_con(c, (t[i] + x[i + 2]^2 for i in 1:8))
    return ExaModel(c)
end

function (@main)(ARGS)
    m = _build_buffered_model()
    result = ipopt(m; print_level = 5)
    println(Core.stdout, "Ipopt status : ", result.status)
    return result.status == 0 ? 0 : 1
end

end # module BufferedApp
