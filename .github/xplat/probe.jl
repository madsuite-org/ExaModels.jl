# Probe: build a tiny bundled cnlp library on this platform (CPU) and load it with CNLPLib.
using Pkg
root = abspath(ARGS[1])
Pkg.activate(; temp = true)
Pkg.develop([PackageSpec(path = root), PackageSpec(path = joinpath(root, "ExaModelsCompiler"))])
Pkg.add(PackageSpec(url = "https://github.com/madsuite-org/cnlplib", subdir = "interfaces/CNLPLib.jl"))
Pkg.add("NLPModels")
using ExaModels, ExaModelsCompiler
function core(N)
    c = ExaModels.ExaCore()
    c, x = ExaModels.add_var(c, N; start = [0.5 + 0.1 * i for i in 1:N])
    c, _ = ExaModels.add_obj(c, 100 * (x[i+1] - x[i]^2)^2 + (1 - x[i])^2 for i in 1:N-1)
    c, _ = ExaModels.add_con(c, x[i]^2 + x[i+1] - 1 for i in 1:N-1)
    c
end
out = joinpath(pwd(), "probelib")
println("== compile")
r = compile_library(out, :rosen => core(10); bundle = true)
println("built ", r.libpath, "  outdir ", r.outdir)
for (d, _, fs) in walkdir(r.outdir), f in fs
    p = joinpath(d, f); println("  ", relpath(p, r.outdir), "  ", filesize(p))
end
println("== load with CNLPLib")
using CNLPLib, NLPModels
lib = CNLPLib.load(r.libpath)
m = CNLPModel(lib, :rosen)
x = m.meta.x0
println("obj ", obj(m, x), "  grad[1] ", grad(m, x)[1], "  ncon ", m.meta.ncon, "  nnzh ", m.meta.nnzh)
println("PROBE-OK")
