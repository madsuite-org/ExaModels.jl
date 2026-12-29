module ExaModelsCompilerTest

    using Test
    using ExaModels, ExaModelsCompiler
    import Pkg
    import RecipeKernels
    import CNLPLib
    import NLPModels
    import NLPModelsIpopt

    # A model with a real objective and a real constraint, sized by `arg.N`:
    #
    #   min  Σ (x[i] - 2)^2      s.t.   x[i] + x[i+1] >= 3,   i = 1 … N-1
    #
    # written exactly as it would be without `arg`, except that the size is left
    # open.  `build` is called twice below — once to compile, once to produce the
    # in-Julia reference the library is checked against.  The default core is the
    # default (non-concrete) mode on purpose: compiling from it is what proves
    # `_concretize` hands juliac the same artifact a `Val(true)` core produces
    # (the `Val(true)` compile path is covered by the main suite's app tests).
    function build(cn = ExaCore(nargs = Val(1)))
        c, N = cn
        @add_var(c, x, N; start = 1.0)
        @add_obj(c, (x[i] - 2.0)^2 for i in 1:N)
        @add_con(c, x[i] + x[i + 1] for i in 1:(N - 1); lcon = 3.0, ucon = Inf)
        return c
    end

    const OUT = get(ENV, "EXAMODELSCOMPILER_TEST_OUT", joinpath(tempdir(), "examodelscompiler_test"))
    # Libraries loaded back into this process are bundled: CNLPLib.load refuses an unbundled
    # library, whose entry points would share this process's runtime and abort on the first
    # call (jl_init_threadtls).
    const INPROC = (; bundle = true)

    # A NAMED function in Main, for the argfun guard test: Main is its own
    # moduleroot, so only the package-ownership check refuses it. Defined here so
    # the world has advanced by the time the guard's preceding probe calls it.
    Main.eval(:(script_argfun(n) = (Int(n),)))

    # A stand-in provider for the `compile_all` template: a package implements the
    # `Val` form, and this stands where that method would be. Defined here so the
    # world has advanced by the time the testset calls it.
    ExaModelsCompiler.compile_all(::Val{Main}; path = "x", kwargs...) = (path, :fromval)

    # A recipe whose blocks are all NAMED — a variable, a parameter and a
    # constraint — so the compiled library has a layout to publish and live
    # parameter state to read and write.
    function pbuild()
        c, N = ExaCore(nargs = Val(1))
        @add_var(c, y, N, 2; start = 0.5)
        @add_par(c, w, 3; value = 1.0)
        @add_con(c, link, y[i, 1] + y[i, 2] for i in 1:N; lcon = 0.0, ucon = 4.0)
        # A DATA-axis constraint — iterating a collection of points, catmix's
        # shape — so the compiled layout query is exercised on the axis kind
        # that once returned status 2 for six of COPS's seventeen models.
        @add_con(
            c, dax, y[t[1], 1] - t[2] for t in [(1, 0.5), (2, 1.5)], j in 1:2;
            lcon = -10.0, ucon = 10.0
        )
        @add_obj(c, w[1] * (y[i, j] - 2.0)^2 for i in 1:N, j in 1:2)
        return c
    end

    # A three-placeholder recipe — a bare size, a NamedTuple carrying a start and
    # a bound, and a table — the data-defined shape the builder ABI exists for.
    function sbuild()
        c, sz, dat, tab = ExaCore(nargs = Val(3))
        @add_var(c, x, sz; start = dat.v0, lvar = dat.lo)
        @add_obj(c, t.w * (x[t.i] - t.s)^2 for t in tab)
        @add_con(c, x[i] + x[i + 1] for i in 1:(sz - 1); lcon = -100.0, ucon = 100.0)
        return c
    end

    # The example values `sbuild` is compiled against, and the instantiation data
    # the compile never sees (different size, different rows).
    const S_EXTAB = [(i = 1, w = 2.0, s = 1.0), (i = 3, w = 1.0, s = 0.5)]
    const S_EXARGS = (4, (v0 = fill(0.5, 4), lo = fill(-10.0, 4)), S_EXTAB)
    const S_N = 6
    const S_V0 = collect(range(0.1, 0.6; length = S_N))
    const S_LO = fill(-5.0, S_N)
    const S_TAB = [(i = 2, w = 1.5, s = 2.0), (i = 5, w = 3.0, s = -1.0), (i = 6, w = 0.5, s = 0.0)]

    function runtests()
        return @testset "ExaModelsCompiler" begin
            include("operators.jl")

            @testset "the example arg is read, not guessed" begin
                c = build()
                # `build`'s core reads its one placeholder as a bare size, so a
                # NamedTuple example cannot instantiate it — refused up front by
                # the probe, with a reason, not discovered inside juliac.
                @test_throws ArgumentError compile_library(OUT, c, (N = 4, v = [1.0]))
                @test_throws ArgumentError compile_library(OUT, c, (x = 1.5,))
                # And a prefix that is not a C identifier is caught before juliac.
                @test_throws ArgumentError compile_library(OUT, c, 4; prefix = "lib-a")
                @test_throws ArgumentError compile_library(OUT, c, 4; prefix = "2fast")
            end

            @testset "builder examples are read, not guessed" begin
                c = build()
                # Types that cannot cross the boundary stay refused with the
                # builder there.
                @test_throws ArgumentError compile_library(OUT, c, "c")
                @test_throws ArgumentError compile_library(OUT, c, 4, "c", [1.0, 2.0])
                # Builder storage is the example's type EXACTLY — looser numeric
                # types are named here, not discovered inside the compiled library.
                @test_throws "Int64/Float64" compile_library(OUT, c, Int32(4), [1.0])
                @test_throws "Int64/Float64" compile_library(OUT, c, 4, Float32[1.0])
                @test_throws "Int64/Float64" compile_library(OUT, c, 4, 1:3)
                # Flattened field names must be distinct across all placeholders.
                @test_throws "both be named" compile_library(OUT, c, (n = 1,), (n = 2.0,))
                # An empty example, and rows with no columns, carry no types.
                @test_throws ArgumentError compile_library(OUT, c, [1.0], Float64[])
                @test_throws "no columns" compile_library(OUT, c, [1.0], [(;), (;)])

                # A one-key integer NamedTuple keeps the `P_new(n)` fast path —
                # the generated constructor rebuilds the key.
                cnt, _ = ExaCore(nargs = Val(1))
                s = ExaModelsCompiler._model_spec("nt", cnt, ((N = 4,),))
                @test s.field === :N
                ntsrc = ExaModelsCompiler._module_source("M", [s])
                @test occursin("(; N = Int(n))", ntsrc)
                @test occursin("nt_new(", ntsrc)
                @test !occursin("function nt_data_begin", ntsrc)   # the comment may NAME it

                # Anything else flattens to the builder: bare values by position,
                # NamedTuple entries by key, and NO `P_new` — the surfaces are
                # disjoint, which is how a consumer routes a lone integer.
                b = ExaModelsCompiler._model_spec(
                    "bs", cnt, (4, (v0 = [1.0], lo = [2.0]), [(i = 1, w = 0.5)]),
                )
                @test b.field isa ExaModelsCompiler.BuilderModel
                @test [f.name for f in b.field.fields] == ["arg1", "v0", "lo", "arg3"]
                bsrc = ExaModelsCompiler._module_source("M", [b])
                @test !occursin("function bs_new(", bsrc)   # `_argtype`'s comment names it
                for sym in (
                        "bs_schema", "bs_data_begin", "bs_set_scalar_i64",
                        "bs_set_scalar_f64", "bs_set_array_i64", "bs_set_array_f64",
                        "bs_set_col_i64", "bs_set_col_f64", "bs_data_ready",
                        "bs_new_from_data", "bs_nargs",
                    )
                    @test occursin(sym, bsrc)
                end
            end

            @testset "a recipe's own package travels into the generated app" begin
                # A modelling library's own function inside the core is the ordinary
                # case, not an exotic one: a per-index start and a size-dependent
                # index set both have to be deferred, and what gets deferred is that
                # library's code.  The core then names a `RecipeKernels` type.
                c, N = ExaCore(nargs = Val(1))
                @add_var(c, x, N; start = Base.Generator(RecipeKernels.alternating, 1:N))
                @add_obj(c, (x[i] - 2.0)^2 for i in 1:N)
                @add_con(c, x[l + 1] + x[l + 2] for l in ExaModels.ArgNode1(RecipeKernels.offsets, N))

                pkgs = ExaModelsCompiler._core_packages(ExaModelsCompiler._concretize(c))
                @test length(pkgs) == 1
                @test only(pkgs).name == "RecipeKernels"
                @test isdir(only(pkgs).dir)

                # A core with nothing but ExaModels in it must not drag anything in:
                # the generated project has to stay exactly as it was for every model
                # that does not need this.
                plain, M = ExaCore(nargs = Val(1))
                @add_var(plain, z, M; start = 1.0)
                @add_obj(plain, (z[i] - 2.0)^2 for i in 1:M)
                @test isempty(ExaModelsCompiler._core_packages(ExaModelsCompiler._concretize(plain)))

                # A package the CALLER is developing — RecipeKernels is path-
                # tracked in this test environment — is pinned in the generated
                # project as a dependency + path source even when no core
                # references it, so the app compiles the code the caller is
                # actually running rather than the registry copy. It is NOT
                # imported: only a core's own packages need that.
                @test any(p -> p.name == "RecipeKernels", ExaModelsCompiler._developed_packages())
                pdir = ExaModelsCompiler._generate_app(
                    [ExaModelsCompiler._model_spec("pl", ExaModelsCompiler._concretize(plain), (4,))],
                    "pl",
                )
                pproj = read(joinpath(pdir, "Project.toml"), String)
                psrc = read(joinpath(pdir, "src", "ExaLib_pl.jl"), String)
                @test occursin("RecipeKernels = {path =", pproj)
                @test !occursin("import RecipeKernels", psrc)

                # Both halves are needed and neither alone is enough: a dependency
                # the app never imports resolves no better than one it never had, so
                # the generated files are checked for the dependency AND the import.
                appdir = ExaModelsCompiler._generate_app(
                    [ExaModelsCompiler._model_spec("rk", ExaModelsCompiler._concretize(c), (8,))], "rk",
                )
                proj = read(joinpath(appdir, "Project.toml"), String)
                src = read(joinpath(appdir, "src", "ExaLib_rk.jl"), String)
                @test occursin("RecipeKernels = \"5c1e4a77", proj)
                @test occursin("RecipeKernels = {path =", proj)
                @test occursin("import RecipeKernels", src)
                # a bundle imports BundleDepot first, so its runtime keeps to its own depot;
                # an unbundled library (this one) uses the installed Julia's, and does not
                @test !occursin("BundleDepot", proj) && !occursin("BundleDepot", src)
                bdir = ExaModelsCompiler._generate_app(
                    [ExaModelsCompiler._model_spec("rk", ExaModelsCompiler._concretize(c), (8,))], "rk";
                    bundle = true,
                )
                bproj = read(joinpath(bdir, "Project.toml"), String)
                bsrc = read(joinpath(bdir, "src", "ExaLib_rk.jl"), String)
                @test occursin("BundleDepot = {path =", bproj) && isfile(joinpath(bdir, "BundleDepot", "src", "BundleDepot.jl"))
                @test findfirst("import BundleDepot", bsrc).start < findfirst("import ExaModels", bsrc).start

                # And the property those two exist for: a *different* process, whose
                # only knowledge of RecipeKernels is what the generated project says,
                # can read the core back and build a model from it.  This is the step
                # that failed before, with `KeyError: PkgId(... "RecipeKernels")`.
                probe = joinpath(appdir, "probe.jl")
                answer = joinpath(appdir, "answer.txt")
                write(
                    probe, """
                    import Pkg
                    Pkg.instantiate(; io = devnull)
                    import ExaModels, Serialization, RecipeKernels
                    core = Serialization.deserialize(joinpath(@__DIR__, "src", "core_rk.jls"))
                    m = ExaModels.ExaModel(core, 12; check = Val(false))
                    write(
                        joinpath(@__DIR__, "answer.txt"),
                        string(m.meta.nvar, ",", m.meta.ncon, ",", m.meta.x0[1], ",", m.meta.x0[2]),
                    )
                    """
                )
                # Keep the child's output: without it a failure here reads as a bare
                # `false`, and the whole point of this assertion is the reason.
                log = IOBuffer()
                ran = success(
                    pipeline(
                        `$(Base.julia_cmd()) --startup-file=no --project=$appdir $probe`;
                        stdout = log, stderr = log,
                    )
                )
                ran || @error "generated app failed to load its core" output =
                    String(take!(log))
                @test ran
                @test isfile(answer) && read(answer, String) == "12,5,-1.2,1.0"

                # An extension is the natural home for a recipe's ExaModels-facing
                # parts, and a type it owns cannot be depended on by name — there is
                # no `RecipeKernelsExaModels` to add to a project.  It has to resolve
                # to the package that carries it, which the app then imports;
                # ExaModels is already imported, so Julia loads the extension itself.
                ext = Base.get_extension(RecipeKernels, :RecipeKernelsExaModels)
                @test ext !== nothing
                e, K = ExaCore(nargs = Val(1))
                @add_var(e, w, K; start = Base.Generator(ext.ramp, 1:K))
                @add_obj(e, (w[i] - 1.0)^2 for i in 1:K)
                epkgs = ExaModelsCompiler._core_packages(ExaModelsCompiler._concretize(e))
                @test length(epkgs) == 1
                @test only(epkgs).name == "RecipeKernels"       # the parent, not the ext
            end

            @testset "out is @name on the search path, or a literal path" begin
                # The same convention the consumers apply to their string spec:
                # any string without the sigil is a local path, exactly as written.
                @test ExaModelsCompiler._resolve_out("rosen", true) == abspath("rosen")
                @test ExaModelsCompiler._resolve_out("./rosen", true) == abspath("./rosen")
                withenv("CNLPLIB_PATH" => nothing) do
                    @test_throws ArgumentError ExaModelsCompiler._resolve_out("@rosen", true)
                end
                withenv("CNLPLIB_PATH" => "/tmp/models") do
                    @test ExaModelsCompiler._resolve_out("@rosen", true) == joinpath("/tmp/models", "rosen")
                    @test ExaModelsCompiler._resolve_out("@rosen", false) == "/tmp/models"
                end
                # The default prefix keeps no sigil.
                @test ExaModelsCompiler._default_out_prefix("@rosen") == "rosen"
                @test_throws ArgumentError ExaModelsCompiler._resolve_out("@", true)
            end

            # Compiling takes minutes, so the library is built once and every
            # behavioural test below reads that one artifact.  Bundled explicitly:
            # this is the bundle-path coverage (the default — unbundled — has its
            # own testset below), and the bundle is the form CNLPLib.jl can
            # load on every OS.
            r = compile_library(joinpath(OUT, "rosen"), build(), 4; bundle = true)

            @testset "the library exists and loads" begin
                @test isfile(r.libpath)
                @test r.prefix == "rosen"
            end

            lib = CNLPLib.load(r.libpath)

            @testset "instantiated at a size the compile never saw" begin
                # Compiled with the example N = 4; instantiated at 25.  If the size
                # had been baked in rather than deferred, this is where it shows.
                N = 25
                m = CNLPLib.CNLPModel(lib, N; prefix = r.prefix)
                ref = ExaModel(build(), N)

                @test m.meta.nvar == ref.meta.nvar == N
                @test m.meta.ncon == ref.meta.ncon == N - 1
                @test m.meta.nnzj == ref.meta.nnzj
                @test m.meta.nnzh == ref.meta.nnzh
                @test m.meta.x0 ≈ ref.meta.x0
                @test m.meta.lcon ≈ ref.meta.lcon
                @test m.meta.ucon ≈ ref.meta.ucon

                x = collect(range(0.5, 3.0; length = N))
                y = collect(range(-1.0, 1.0; length = N - 1))

                @test NLPModels.obj(m, x) ≈ NLPModels.obj(ref, x)
                @test NLPModels.grad(m, x) ≈ NLPModels.grad(ref, x)
                @test NLPModels.cons(m, x) ≈ NLPModels.cons(ref, x)

                jr, jc = NLPModels.jac_structure(m)
                rr, rc = NLPModels.jac_structure(ref)
                @test jr == rr && jc == rc
                @test NLPModels.jac_coord(m, x) ≈ NLPModels.jac_coord(ref, x)

                hr, hc = NLPModels.hess_structure(m)
                sr, sc = NLPModels.hess_structure(ref)
                @test hr == sr && hc == sc
                @test NLPModels.hess_coord(m, x, y; obj_weight = 0.5) ≈
                    NLPModels.hess_coord(ref, x, y; obj_weight = 0.5)
            end

            @testset "instances are independent" begin
                m1 = CNLPLib.CNLPModel(lib, 6; prefix = r.prefix)
                m2 = CNLPLib.CNLPModel(lib, 11; prefix = r.prefix)
                @test m1.meta.nvar == 6
                @test m2.meta.nvar == 11
                # The second instantiation must not have disturbed the first.
                @test NLPModels.obj(m1, fill(1.0, 6)) ≈ 6.0
                @test NLPModels.obj(m2, fill(1.0, 11)) ≈ 11.0
            end

            @testset "the recipe library declares its arity" begin
                @test ccall(
                    CNLPLib.Libdl.dlsym(lib.handle, Symbol(r.prefix, "_nargs")),
                    Int64, ()
                ) == 1
            end

            @testset "a fixed core — no placeholders — compiles with no args" begin
                # A declared-arity recipe without examples is refused up front,
                # naming what is missing. Pinned to the guard's own message: the
                # instantiation probe would also throw an ArgumentError, so a bare
                # type match could not tell the guard from its backstop.
                @test_throws "declared 1 placeholder" compile_library(OUT, build())

                # A complete model, built in the default (non-concrete) mode and
                # compiled without example values.
                n = 7
                c = ExaCore()
                @add_var(c, x, n; start = 1.0)
                @add_obj(c, (x[i] - 2.0)^2 for i in 1:n)
                @add_con(c, x[i] + x[i + 1] for i in 1:(n - 1); lcon = 3.0, ucon = Inf)
                ref = ExaModel(c)

                # Compiled through the `@name` spelling: installs on the search
                # path, with the prefix defaulting to the name.  Bundled, so the
                # in-Julia consumption below works on every OS — and a second
                # bundle in one process is the salt-collision regression case.
                f = withenv("CNLPLIB_PATH" => OUT) do
                    compile_library("@fixed", c; bundle = true)
                end
                @test f.outdir == joinpath(OUT, "fixed")
                @test f.prefix == "fixed"
                @test isfile(f.libpath)
                flib = CNLPLib.load(f.libpath)

                # The library says it consumes no instantiation arguments.
                @test ccall(
                    CNLPLib.Libdl.dlsym(flib.handle, Symbol(f.prefix, "_nargs")),
                    Int64, ()
                ) == 0

                # The whole chain with no instance data anywhere: CNLPLib
                # consults `_nargs` and instantiates from nothing but the handle.
                m3 = CNLPLib.CNLPModel(flib; prefix = f.prefix)
                @test m3.meta.nvar == n

                # `_new` keeps its one-integer C signature and ignores the value:
                # any integer instantiates the same fixed model.
                m = CNLPLib.CNLPModel(flib, 0; prefix = f.prefix)
                @test m.meta.nvar == ref.meta.nvar == n
                @test m.meta.ncon == ref.meta.ncon == n - 1
                @test m.meta.x0 ≈ ref.meta.x0

                x = collect(range(0.5, 3.0; length = n))
                @test NLPModels.obj(m, x) ≈ NLPModels.obj(ref, x)
                @test NLPModels.grad(m, x) ≈ NLPModels.grad(ref, x)
                @test NLPModels.cons(m, x) ≈ NLPModels.cons(ref, x)

                m2 = CNLPLib.CNLPModel(flib, 999; prefix = f.prefix)
                @test m2.meta.nvar == n
            end

            # Constraints over one iterator share their Hessian entries. Which ones do is found
            # when the library builds an instance, so that search is compiled with it.
            @testset "constraints that share Hessian entries" begin
                local lib, c, sz, br, core, n, ref, apart, m, x, y, s
                function flows(c, n, br)
                    @add_var(c, v, n; start = 1.1)
                    @add_var(c, a, n; start = 0.2)
                    @add_obj(c, (v[i] - 1.0)^2 + a[i]^2 for i in 1:n)
                    @add_con(c, p, v[i]^2 for i in 1:n; lcon = -10.0, ucon = 10.0)
                    @add_con(c, (b.g * v[b.f] * v[b.t] * cos(a[b.f] - a[b.t]))^2 for b in br; lcon = -Inf, ucon = 9.0)
                    @add_con!(c, p[b.f] + b.g * v[b.f] * v[b.t] * cos(a[b.f] - a[b.t]) for b in br)
                    @add_con!(c, p[b.t] + b.g * v[b.t] * v[b.f] * sin(a[b.t] - a[b.f]) for b in br)
                    return c
                end
                table(n) = [(f = i, t = i % n + 1, g = 1.0 + 0.1i) for i in 1:n]
                c, sz, br = ExaCore(; concrete = Val(true), nargs = Val(2))
                core = flows(c, sz, br)
                lib = compile_library(joinpath(OUT, "shared"), core, 4, table(4); INPROC...)
                n = 6
                ref = ExaModel(core, n, table(n))
                apart = ExaModel(core, n, table(n); group_constraints = false)
                @test ref.meta.nnzh < apart.meta.nnzh
                m = CNLPLib.CNLPModel(CNLPLib.load(lib.libpath), n, table(n); prefix = lib.prefix)
                @test m.meta.nnzh == ref.meta.nnzh
                @test NLPModels.hess_structure(m) == NLPModels.hess_structure(ref)
                x = collect(range(0.5, 1.5; length = 2n))
                y = collect(range(-1.0, 1.0; length = ref.meta.ncon))
                @test NLPModels.hess_coord(m, x, y) ≈ NLPModels.hess_coord(ref, x, y)
                @test NLPModels.hess(m, x, y) ≈ NLPModels.hess(apart, x, y)
                @test NLPModels.cons(m, x) ≈ NLPModels.cons(apart, x)
                s = NLPModelsIpopt.ipopt(m; print_level = 0)
                @test s.status == :first_order
                @test s.objective ≈ NLPModelsIpopt.ipopt(apart; print_level = 0).objective
            end

            @testset "the default — unbundled — is a single file, loadable everywhere" begin
                # No `bundle` argument: this is what `compile_library` emits by
                # default — one ~2 MB library rather than an 80 MB directory,
                # linked against the installed Julia.
                u = compile_library(joinpath(OUT, "flat"), build(), 4)
                @test isfile(u.libpath)
                @test u.libpath == joinpath(
                    u.outdir, "lib" * u.prefix * "." * Base.BinaryPlatforms.platform_dlext()
                )
                @test !isdir(joinpath(u.outdir, "lib", "julia"))     # not a bundle
                @test filesize(u.libpath) < 20_000_000
                @test filesize(u.libpath) < filesize(r.libpath) * 10 # far smaller than bundled

                if Sys.islinux()
                    # Loaded into this process as-is it would abort on its first
                    # call, so CNLPLib refuses it, reading its NEEDED entries. The
                    # Python leg below is the consumer for this form.
                    @test_throws ArgumentError CNLPLib.load(u.libpath)
                end
            end

            @testset "several models in one library" begin
                # One library carrying three models: the same recipe under two
                # names — so the two are known to be genuinely separate, not one
                # model aliased twice — and a fixed model taking no instantiation
                # data at all.  Compiling takes minutes, so this is the suite's
                # only multi-model build.
                n = 5
                fc = ExaCore()
                @add_var(fc, z, n; start = 1.0)
                @add_obj(fc, (z[i] - 4.0)^2 for i in 1:n)
                fref = ExaModel(fc)

                g = compile_library(
                    joinpath(OUT, "grid"),
                    :sized => (build(), 4),
                    :other => (build(), 6),
                    :flat => fc;
                    INPROC...,
                )

                @test g.prefixes == ["sized", "other", "flat"]
                @test isfile(g.libpath)
                # The FILE is named after `out`, not after any one model. This is
                # what separates one multi-model library from three single-model
                # ones, and it is what a consumer resolves `@grid` against.
                @test basename(g.libpath) ==
                    "libgrid." * Base.BinaryPlatforms.platform_dlext()

                glib = CNLPLib.load(g.libpath)

                # Each model declares its own arity, out of the one library.
                @test ccall(
                    CNLPLib.Libdl.dlsym(glib.handle, :sized_nargs), Int64, ()
                ) == 1
                @test ccall(
                    CNLPLib.Libdl.dlsym(glib.handle, :other_nargs), Int64, ()
                ) == 1
                @test ccall(
                    CNLPLib.Libdl.dlsym(glib.handle, :flat_nargs), Int64, ()
                ) == 0

                # Instances of three different models, from one library, at once —
                # and at sizes neither compile saw (the examples were 4 and 6).
                a = CNLPLib.CNLPModel(glib, 9; prefix = "sized")
                b = CNLPLib.CNLPModel(glib, 13; prefix = "other")
                c = CNLPLib.CNLPModel(glib; prefix = "flat")
                @test a.meta.nvar == 9
                @test b.meta.nvar == 13
                @test c.meta.nvar == n

                # Separate instance tables, not one shared counter: each model's
                # first instance is id 1.  Sharing a table would number these
                # 1, 2, 3, so this is what actually distinguishes the two designs.
                @test a.id == b.id == c.id == 1

                # And no model's instantiation disturbed another's.
                @test NLPModels.obj(a, fill(1.0, 9)) ≈ 9.0
                @test NLPModels.obj(b, fill(1.0, 13)) ≈ 13.0
                @test NLPModels.obj(c, fill(1.0, n)) ≈ NLPModels.obj(fref, fill(1.0, n))

                # Each still evaluates as its own core, against an in-Julia
                # reference — the derivatives too, not just the sizes.
                aref = ExaModel(build(), 9)
                x = collect(range(0.5, 3.0; length = 9))
                y = collect(range(-1.0, 1.0; length = 8))
                @test NLPModels.obj(a, x) ≈ NLPModels.obj(aref, x)
                @test NLPModels.grad(a, x) ≈ NLPModels.grad(aref, x)
                @test NLPModels.cons(a, x) ≈ NLPModels.cons(aref, x)
                @test NLPModels.jac_coord(a, x) ≈ NLPModels.jac_coord(aref, x)
                @test NLPModels.hess_coord(a, x, y; obj_weight = 0.5) ≈
                    NLPModels.hess_coord(aref, x, y; obj_weight = 0.5)

                # The consumer's own spelling for this selection is
                # `CNLPModel(glib, :sized, 9)` — the same prefix, named as a
                # symbol; it is exercised in CNLPLib' own suite.
            end

            @testset "a multi-model library is checked before it is compiled" begin
                # Every one of these is refused in this process, before any code is
                # generated and long before juliac runs.
                c = build()
                @test_throws ArgumentError compile_library(OUT)          # no models
                @test_throws "is not a model" compile_library(OUT, :a => 5)
                @test_throws "names no core" compile_library(OUT, :a => ())
                @test_throws "must begin with an `ExaCore`" compile_library(OUT, :a => (4, c))
                @test_throws "both named `a`" compile_library(OUT, :a => (c, 4), :a => (c, 5))
                @test_throws "must be a C identifier" compile_library(
                    OUT, Symbol("2bad") => (c, 4)
                )
                # The per-model checks are the single-model ones, and the message
                # names which model is at fault: two bare integers flatten to a
                # perfectly valid two-field schema, but this core declared ONE
                # placeholder, so the probe refuses before juliac spends minutes.
                @test_throws "`b`: the example values do not instantiate" compile_library(
                    OUT, :a => (c, 4), :b => (c, 4, 5)
                )
                @test_throws "`b`: this core declared 1 placeholder" compile_library(
                    OUT, :a => (c, 4), :b => c
                )
                # `prefix =` has no meaning when the names supply the prefixes.
                @test_throws MethodError compile_library(OUT, :a => (c, 4); prefix = "z")
            end

            @testset "compile_all is a template packages implement" begin
                # A package that has not implemented it says so, and says where it
                # would go — the likely cause is an extension that is not loaded.
                @test_throws "does not implement `compile_all`" ExaModelsCompiler.compile_all(
                    Val(Base); path = "/tmp/nope"
                )
                # A package implements the `Val` form; callers name the package
                # and the wrapper forwards. (The stand-in method is defined at the
                # top of this file: a method defined inside the testset would be
                # too new for a call in the same scope to see.)
                @test ExaModelsCompiler.compile_all(Val(Main); path = "y") == ("y", :fromval)
                @test ExaModelsCompiler.compile_all(Main; path = "y") == ("y", :fromval)

                # `select` is the shared half: the same `only`/`exclude` contract
                # for every provider, and a typo is refused rather than quietly
                # compiling a library with a model missing.
                models = [:a => (1,), :b => (2,), :c => (3,)]
                @test first.(ExaModelsCompiler.select(models)) == [:a, :b, :c]
                @test first.(ExaModelsCompiler.select(models; only = [:c, :a])) == [:a, :c]
                @test first.(ExaModelsCompiler.select(models; exclude = ["b"])) == [:a, :c]
                @test first.(ExaModelsCompiler.select(models; only = [:a, :b], exclude = [:a])) == [:b]
                @test_throws "no model named `d`" ExaModelsCompiler.select(models; only = [:d])
                @test_throws "no model named `d`" ExaModelsCompiler.select(models; exclude = [:d])
                @test_throws "selected no models" ExaModelsCompiler.select(models; only = [:a], exclude = [:a])

            end

            @testset "an argument function is checked before it is compiled" begin
                c = build()
                # Examples are the FUNCTION's arguments; none means nothing to pin.
                @test_throws "the examples are the arguments" compile_library(
                    OUT, c; argfun = RecipeKernels.doubled_args
                )
                # One value crosses the boundary; give the function one.
                @test_throws "exactly one argument" compile_library(
                    OUT, c, 4, 5; argfun = RecipeKernels.doubled_args
                )
                # A float is neither of the two shapes the boundary carries.
                @test_throws "one string or one 64-bit integer" compile_library(
                    OUT, c, 1.5; argfun = RecipeKernels.doubled_args
                )
                # The function must return the argument tuple the core takes.
                @test_throws "must return the argument TUPLE" compile_library(
                    OUT, c, 4; argfun = RecipeKernels.alternating
                )
                # Anonymous functions have no name for the library to call.
                @test_throws "named function" compile_library(OUT, c, 4; argfun = n -> (n,))
                # A NAMED function in Main is its own moduleroot and used to pass
                # the guard — but the generated app calls the function by name
                # from another process, so nothing outside a package is reachable.
                # Before the guard learned this, it surfaced as unresolved
                # getglobal(Main, ...) verifier errors after minutes of juliac.
                # (Defined at the top of this file: evaluating it here would leave
                # it too new for the probe call that precedes the guard.)
                @test_throws "defined in a script" compile_library(
                    OUT, c, 4; argfun = Main.script_argfun
                )

                # An EXTENSION-owned function passes every root-module predicate —
                # an extension is its own moduleroot, and `_owning_package` maps it
                # to its parent — but the generated app imports only packages, so
                # `RecipeKernelsExaModels.exttables` would be an UndefVarError
                # inside generated code.  The guard must refuse it up front, with
                # the move-to-the-parent advice.
                ext = Base.get_extension(RecipeKernels, :RecipeKernelsExaModels)
                @test ext !== nothing
                @test_throws "package extension" compile_library(
                    OUT, c, 4; argfun = ext.exttables
                )
                # The pair spelling: a Function in second position is the argfun —
                # nothing callable can ever be a model argument.
                co, fn, rest = ExaModelsCompiler._core_and_args(:m, (c, RecipeKernels.doubled_args, 4))
                @test fn === RecipeKernels.doubled_args && rest == (4,)
            end

            @testset "a solution writer is checked before it is compiled" begin
                c = build()
                w = (:summary => RecipeKernels.summary_writer,)
                # The writer is handed the argument-function value, so a model
                # without one has nothing to hand it.
                @test_throws "need a model with an argument function" compile_library(
                    OUT, c, 4; writers = w
                )
                @test_throws "a writer must be a named function" compile_library(
                    OUT, c, 4; argfun = RecipeKernels.doubled_args,
                    writers = (:summary => (out, args...; kw...) -> nothing,)
                )
                @test_throws "prefix must be a C identifier" compile_library(
                    OUT, c, 4; argfun = RecipeKernels.doubled_args,
                    writers = (Symbol("bad name") => RecipeKernels.summary_writer,)
                )
                @test_throws "two writers are both named" compile_library(
                    OUT, c, 4; argfun = RecipeKernels.doubled_args, writers = (w..., w...)
                )
                @test_throws "failed on the example instance" compile_library(
                    OUT, c, 4; argfun = RecipeKernels.doubled_args,
                    writers = (:bad => RecipeKernels.alternating,)
                )
                @test_throws "names a model `nope`" compile_library(
                    OUT, :m => (c, RecipeKernels.doubled_args, 4); writers = (:nope => w,)
                )
                # A valid writer reaches the generated source as a named call.
                s = ExaModelsCompiler._with_writers(
                    ExaModelsCompiler._model_spec("m", c, RecipeKernels.parsed_args, ("4",)), w
                )
                src = ExaModelsCompiler._model_source(s)
                @test occursin("function m_write_summary(", src)
                @test occursin("RecipeKernels.summary_writer(", src)
                @test occursin("push!(ARGIN_m, s)", src)
                @test occursin("Int64(1)", ExaModelsCompiler._writers_source("m", s.writers))
                @test occursin("Int64(0)", ExaModelsCompiler._writers_source("m", ExaModelsCompiler.Writer[]))
            end

            @testset "reports are checked before they are compiled" begin
                c = build()
                rp = (instance = RecipeKernels.instance_report,)
                @test_throws "need a model with an argument function" compile_library(OUT, c, 4; reports = rp)
                @test_throws "a report is `instance` or `solution`" compile_library(
                    OUT, c, 4; argfun = RecipeKernels.doubled_args, reports = (before = RecipeKernels.instance_report,)
                )
                @test_throws "a report must be a named function" compile_library(
                    OUT, c, 4; argfun = RecipeKernels.doubled_args, reports = (instance = (arg, m) -> "x",)
                )
                @test_throws "not a String" compile_library(
                    OUT, c, 4; argfun = RecipeKernels.doubled_args, reports = (instance = RecipeKernels.count_report,)
                )
                @test_throws "names a model `nope`" compile_library(
                    OUT, :m => (c, RecipeKernels.doubled_args, 4); reports = (:nope => rp,)
                )
                s = ExaModelsCompiler._with_reports(
                    ExaModelsCompiler._model_spec("m", c, RecipeKernels.parsed_args, ("4",)), rp
                )
                src = ExaModelsCompiler._model_source(s)
                @test occursin("function m_report_instance(", src) && occursin("function m_report_solution(", src)
                @test occursin("RecipeKernels.instance_report(", src)
                @test !occursin(
                    "report_instance", ExaModelsCompiler._model_source(
                        ExaModelsCompiler._model_spec("m", c, RecipeKernels.parsed_args, ("4",))
                    )
                )
            end

            @testset "sense, writers and start readers in the cnlp sign convention" begin
                let   # local names: this runs inside `runtests()`, whose later testsets reuse them
                    function sbuild(minimize)
                        c, N = ExaCore(nargs = Val(1), minimize = minimize)
                        @add_var(c, x, N; start = 0.5, lvar = 0.0, uvar = 1.0)
                        @add_obj(c, (x[i] - 0.3)^2 for i in 1:N)
                        @add_con(c, x[i] + x[i + 1] for i in 1:(N - 1); lcon = 0.0, ucon = 2.0)
                        return c
                    end
                    w = (:summary => RecipeKernels.summary_writer,)
                    rd = (start = (:cst => RecipeKernels.const_start, :short => RecipeKernels.short_start),)
                    sr = compile_library(
                        joinpath(OUT, "sense"),
                        :mx => (sbuild(false), RecipeKernels.parsed_args, "4"),
                        :mn => (sbuild(true), RecipeKernels.parsed_args, "4");
                        writers = (:mx => w, :mn => w), readers = (:mx => rd, :mn => rd), bundle = true,
                        reports = (
                            :mx => (instance = RecipeKernels.instance_report, solution = RecipeKernels.solution_report),
                            :mn => (instance = RecipeKernels.instance_report,),
                        ),
                    )
                    slib = CNLPLib.load(sr.libpath)
                    dl(s) = CNLPLib.Libdl.dlsym(slib.handle, s)
                    @test ccall(dl(:cnlp_abi_version), Int64, ()) == 2
                    for (p, mn) in (("mx", 0), ("mn", 1))
                        sym(s) = dl(Symbol(p, "_", s))
                        σ = mn == 1 ? 1.0 : -1.0
                        id = ccall(sym(:new_str), Int64, (Cstring,), "4")
                        @test id > 0
                        @test ccall(sym(:minimize), Int64, (Int64,), id) == mn
                        # the tiers' default names exist and say "none"
                        @test ccall(sym(:default_writer), Int64, (Int64, Ptr{UInt8}, Int64), id, C_NULL, 0) == 0
                        @test ccall(sym(:default_reader), Int64, (Ptr{UInt8}, Int64), C_NULL, 0) == 0
                        # a start reader returns NLPModels-convention multipliers; the library
                        # hands out the cnlp convention: negated when maximizing
                        f = joinpath(mktempdir(), "start.txt"); write(f, "0.25\n")
                        x0, y0, zl, zu = zeros(4), zeros(3), zeros(4), zeros(4)
                        @test ccall(
                            sym(:start_from_cst), Int64, (Int64, Cstring, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}),
                            id, f, x0, y0, zl, zu
                        ) == 0
                        @test x0 == fill(0.25, 4) && y0 == fill(σ * 0.25, 3)
                        @test zl == fill(σ * 0.25, 4) && zu == fill(σ * 0.5, 4)
                        @test ccall(
                            sym(:start_from_short), Int64, (Int64, Cstring, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}),
                            id, f, x0, y0, zl, zu
                        ) == 3            # wrong length
                        # a writer takes the cnlp convention and hands its function NLPModels'
                        out = joinpath(mktempdir(), "summary.txt")
                        @test ccall(
                            sym(:write_summary), Int64, (Int64, Cstring, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}, Cdouble, Cstring),
                            id, out, ones(4), ones(3), ones(4), fill(2.0, 4), 1.5, "solved"
                        ) == 0
                        words = split(readline(out))
                        @test parse.(Float64, words[6:8]) == σ .* [3.0, 4.0, 8.0]   # Σy, Σzl, Σzu
                        # reports: copied out, the solution report in the NLPModels convention
                        # like a writer; `mn` has no solution report (0, nothing to report)
                        n = ccall(sym(:report_instance), Int64, (Int64, Ptr{UInt8}, Int64), id, C_NULL, 0)
                        b = zeros(UInt8, n)
                        @test ccall(sym(:report_instance), Int64, (Int64, Ptr{UInt8}, Int64), id, b, n) == n
                        @test String(b) == "instance: nvar 4 ncon 3"
                        @test ccall(sym(:report_instance), Int64, (Int64, Ptr{UInt8}, Int64), 99, C_NULL, 0) == -1
                        rs(buf, cap) = ccall(
                            sym(:report_solution), Int64,
                            (Int64, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}, Cdouble, Cstring, Ptr{UInt8}, Int64),
                            id, ones(4), ones(3), ones(4), fill(2.0, 4), 1.5, "solved", buf, cap
                        )
                        if p == "mx"
                            n = rs(C_NULL, 0); b = zeros(UInt8, n)
                            @test rs(b, n) == n
                            @test String(b) == string("solution: solved 1.5 ", σ * 3.0, " ", σ * 4.0, " ", σ * 8.0)
                        else
                            @test rs(C_NULL, 0) == 0
                        end
                    end
                end
            end

            @testset "a structured model instantiates through the builder" begin
                # One compile carries every surface — builder, one-knob, and both
                # argument-function kinds — in one library: the surface is per
                # prefix, not per file.
                sb = compile_library(
                    joinpath(OUT, "structs"),
                    :structm => (sbuild(), S_EXARGS...),
                    :knob => (build(), 4),
                    :dbl => (build(), RecipeKernels.doubled_args, 4),
                    :strd => (build(), RecipeKernels.parsed_args, "6"),
                    :lay => (pbuild(), 3);
                    writers = (:strd => (:summary => RecipeKernels.summary_writer,),),
                    INPROC...,
                )
                @test sb.prefixes == ["structm", "knob", "dbl", "strd", "lay"]
                slib = CNLPLib.load(sb.libpath)
                # The library ANNOUNCES what it carries — the catalogue read back
                # through the consumer, from the compiled artifact itself, so a
                # caller holding only this path discovers all five by name.
                @test CNLPLib.available_models(slib) ==
                    [:structm, :knob, :dbl, :strd, :lay]

                # The builder model exports no one-integer constructor; the knob
                # model exports no builder. Disjoint, as the consumers assume.
                dl(s) = CNLPLib.Libdl.dlsym(slib.handle, s; throw_error = false)
                @test dl(:structm_new) === nothing
                @test dl(:structm_data_begin) !== nothing
                @test dl(:knob_new) !== nothing
                @test dl(:knob_data_begin) === nothing
                @test ccall(dl(:structm_nargs), Int64, ()) == 4

                # The published schema is the flattened example: bare values by
                # position, NamedTuple entries by key, the table with its columns.
                sj = CNLPLib.schema_json(slib; prefix = "structm")
                for needle in (
                        "\"arg1\"", "\"v0\"", "\"lo\"",
                        """{"name":"arg3","kind":"table","columns":[{"name":"i","type":"i64"},{"name":"w","type":"f64"},{"name":"s","type":"f64"}]}""",
                    )
                    @test occursin(needle, sj)
                end

                # Instantiated at a size and data the compile never saw, through
                # the consumer's positional spelling — one value per schema field.
                m = CNLPLib.CNLPModel(slib, S_N, S_V0, S_LO, S_TAB; prefix = "structm")
                ref = ExaModel(sbuild(), S_N, (v0 = S_V0, lo = S_LO), S_TAB)

                @test m.meta.nvar == ref.meta.nvar == S_N
                @test m.meta.ncon == ref.meta.ncon == S_N - 1
                @test m.meta.x0 ≈ ref.meta.x0
                @test m.meta.lvar ≈ ref.meta.lvar

                x = collect(range(0.5, 3.0; length = S_N))
                y = collect(range(-1.0, 1.0; length = S_N - 1))
                @test NLPModels.obj(m, x) ≈ NLPModels.obj(ref, x)
                @test NLPModels.grad(m, x) ≈ NLPModels.grad(ref, x)
                @test NLPModels.cons(m, x) ≈ NLPModels.cons(ref, x)
                @test NLPModels.jac_coord(m, x) ≈ NLPModels.jac_coord(ref, x)
                @test NLPModels.hess_coord(m, x, y; obj_weight = 0.5) ≈
                    NLPModels.hess_coord(ref, x, y; obj_weight = 0.5)

                # A second builder instance and the sibling knob model, with the
                # first instance undisturbed.
                m2 = CNLPLib.CNLPModel(
                    slib, 4, fill(0.5, 4), fill(-10.0, 4), S_EXTAB; prefix = "structm",
                )
                @test m2.meta.nvar == 4
                @test NLPModels.obj(m, x) ≈ NLPModels.obj(ref, x)
                k = CNLPLib.CNLPModel(slib, 7; prefix = "knob")
                @test k.meta.nvar == 7

                # The third surface: argument functions of both kinds, in the same
                # library. `_argtype` publishes what each model instantiates FROM,
                # as a signature — so a consumer learns how to call a model it has
                # never seen, instead of probing for symbols and guessing.
                function ak(s)
                    fp = dl(Symbol(s, :_argtype))
                    n = ccall(fp, Int64, (Ptr{UInt8}, Int64), C_NULL, Int64(0))
                    b = Vector{UInt8}(undef, Int(n))
                    ccall(fp, Int64, (Ptr{UInt8}, Int64), b, n)
                    String(b)
                end
                @test ak("knob") == "int|size"
                @test ak("dbl") == "int|argument to the model's own function"
                @test ak("strd") == "string|argument to the model's own function"
                # A structured model reports every field, with its name after the
                # type — the same information the schema carries, in the form a
                # caller needs to write the call.
                @test ak("structm") ==
                    "int|arg1,Vector{f64}|v0,Vector{f64}|lo,Table{i::int w::f64 s::f64}|arg3"
                # Every model answers, including the ones with no builder schema:
                # that is the point of publishing types rather than a schema only
                # structured models have.
                @test ak("lay") == "int|size"
                # :int kind — `P_new(n)` hands n to the function (size 2n here).
                dm = CNLPLib.CNLPModel(slib, 5; prefix = "dbl")
                @test dm.meta.nvar == 10
                # :str kind — `P_new_str` instantiates; `P_new` is not its entry
                # point and returns the documented failure value.
                sid = ccall(dl(:strd_new_str), Int64, (Cstring,), "6")
                @test sid > 0
                @test ccall(dl(:strd_nvar), Int64, (Int64,), sid) == 6
                @test ccall(dl(:strd_new), Int64, (Int64,), 4) == 0

                # The solution writer: discoverable by name, and handed this
                # instance's own argument and the caller's solution.
                @test ccall(dl(:strd_nwriters), Int64, ()) == 1
                @test ccall(dl(:knob_nwriters), Int64, ()) == 0
                wbuf = zeros(UInt8, 16)
                wn = ccall(dl(:strd_writer_name), Int64, (Int64, Ptr{UInt8}, Int64), 0, wbuf, 16)
                @test String(wbuf[1:wn]) == "summary"
                @test ccall(dl(:strd_writer_name), Int64, (Int64, Ptr{UInt8}, Int64), 1, wbuf, 16) == -1
                wx, wy = collect(1.0:6.0), fill(0.5, 5)
                wzl, wzu = fill(0.25, 6), fill(2.0, 6)
                wout = tempname()
                @test ccall(
                    dl(:strd_write_summary), Int64,
                    (Int64, Cstring, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}, Cdouble, Cstring),
                    sid, wout, wx, wy, wzl, wzu, 1.5, "done"
                ) == 0
                @test readline(wout) == "6 6 6 21.0 5 2.5 1.5 12.0 1.5 done"
                @test ccall(
                    dl(:strd_write_summary), Int64,
                    (Int64, Cstring, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}, Cdouble, Cstring),
                    99, wout, wx, wy, wzl, wzu, 1.5, "done"
                ) == 1
                # A writer that throws (an unwritable path) reports 2, not a crash.
                @test ccall(
                    dl(:strd_write_summary), Int64,
                    (Int64, Cstring, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}, Cdouble, Cstring),
                    sid, joinpath(wout, "no", "such"), wx, wy, wzl, wzu, 1.5, "done"
                ) == 2

                # ── the layout surface: named blocks, addressable from a
                # library alone ─────────────────────────────────────────────────
                # `pbuild` names a variable, a parameter and a constraint; the
                # library publishes each one's kind, offset, length and dims, at
                # the size THIS instance was built at (3 here, not the example's).
                lid = ccall(dl(:lay_new), Int64, (Int64,), 3)
                @test lid > 0
                @test ccall(dl(:lay_nblocks), Int64, (Int64,), lid) == 4

                function block(k)
                    out = zeros(Int64, 8)
                    @test ccall(dl(:lay_block), Int64, (Int64, Int64, Ptr{Int64}), lid, Int64(k), out) == 0
                    nb = zeros(UInt8, 64)
                    n = ccall(
                        dl(:lay_block_name), Int64,
                        (Int64, Int64, Ptr{UInt8}, Int64), lid, Int64(k), nb, Int64(64)
                    )
                    (
                        name = String(nb[1:n]), kind = out[1], offset = out[2],
                        len = out[3], dims = out[5:(4 + out[4])],
                    )
                end
                bs = [block(k) for k in 0:3]
                @test [b.name for b in bs] == ["y", "w", "link", "dax"]
                @test [b.kind for b in bs] == [0, 2, 1, 1]     # var, par, con, con
                # The data axis reports by its length: dims (2, 2), and at THIS
                # instance's size regardless of N.
                @test bs[4].dims == [2, 2] && bs[4].len == 4
                # The variable is 3x2 at this instance — dims, not just a length,
                # so a consumer can reshape a solution slice the way ExaModels does.
                @test bs[1].dims == [3, 2] && bs[1].len == 6 && bs[1].offset == 0
                @test bs[2].len == 3                            # parameter w
                @test bs[3].len == 3 && bs[3].dims == [3]       # constraint link
                # A second instance at another size reports ITS layout, which is
                # what makes this instance state rather than library state.
                lid2 = ccall(dl(:lay_new), Int64, (Int64,), 5)
                @test block(0).len == 6                          # first, undisturbed
                out2 = zeros(Int64, 8)
                ccall(dl(:lay_block), Int64, (Int64, Int64, Ptr{Int64}), lid2, Int64(0), out2)
                @test out2[3] == 10 && out2[5:6] == Int64[5, 2]

                # Parameters are live state: read them back, write them, and see
                # the WRITE REACH EVALUATION — the objective is w[1]*(y-2)^2 over
                # 6 entries, so at y = 0 it is 24 w[1]. Checking the value rather
                # than just the round-trip is what distinguishes a parameter that
                # is state from one baked in at compile time.
                objat(id, x) = (
                    o = Ref{Cdouble}(0.0);
                    @test ccall(
                        dl(:lay_obj), Int64, (Int64, Ptr{Cdouble}, Ptr{Cdouble}),
                        id, x, o
                    ) == 0; o[]
                )
                y0 = zeros(Cdouble, 6)
                vals = zeros(Cdouble, 3)
                @test ccall(
                    dl(:lay_get_value), Int64,
                    (Int64, Int64, Ptr{Cdouble}, Int64), lid, Int64(1), vals, Int64(3)
                ) == 0
                @test vals == [1.0, 1.0, 1.0]
                @test objat(lid, y0) ≈ 24.0
                @test ccall(
                    dl(:lay_set_value), Int64, (Int64, Int64, Ptr{Cdouble}, Int64),
                    lid, Int64(1), [2.0, 3.0, 4.0], Int64(3)
                ) == 0
                @test ccall(
                    dl(:lay_get_value), Int64,
                    (Int64, Int64, Ptr{Cdouble}, Int64), lid, Int64(1), vals, Int64(3)
                ) == 0
                @test vals == [2.0, 3.0, 4.0]
                @test objat(lid, y0) ≈ 48.0                     # w[1] = 2 now
                # And the OTHER instance is untouched. Parameter state is per
                # instance because a model copies the core's θ when it is built
                # (ExaModels' `ExaModel` constructor): without that copy every
                # instance of a compiled recipe would share one parameter vector,
                # since `instantiate` passes a placeholder-free container through
                # by identity. This assertion is what would catch losing it.
                @test objat(lid2, zeros(Cdouble, 10)) ≈ 40.0    # 10 entries, w[1] = 1
                # A non-parameter block and a wrong length are refused, not aborts.
                @test ccall(
                    dl(:lay_set_value), Int64, (Int64, Int64, Ptr{Cdouble}, Int64),
                    lid, Int64(0), [1.0], Int64(1)
                ) == 1          # `y` is a variable
                @test ccall(
                    dl(:lay_set_value), Int64, (Int64, Int64, Ptr{Cdouble}, Int64),
                    lid, Int64(1), [1.0], Int64(1)
                ) == 3          # wrong length

                # Wrong-arity and incomplete data are the consumer's errors, not
                # aborts: the consumer checks them against the published schema.
                @test_throws ArgumentError CNLPLib.CNLPModel(
                    slib, S_N, S_V0; prefix = "structm"
                )

                # And a solve through the builder-instantiated model.
                res = NLPModelsIpopt.ipopt(m; print_level = 0)
                refres = NLPModelsIpopt.ipopt(ref; print_level = 0)
                @test res.status == refres.status
                @test res.objective ≈ refres.objective atol = 1.0e-6
            end

            @testset "the Python consumer reads the same model" begin
                # cnlplib (Python) is an unrelated package (https://github.com/madsuite-org/cnlplib),
                # so this leg is skipped rather than failed when it is not present.
                # It is pure Python over ctypes+numpy, hence usable straight from a
                # source checkout — point CNLPLIB_PY at one.
                pysrc = get(
                    ENV, "CNLPLIB_PY",
                    get(ENV, "CNLPMODELS_PY", joinpath(homedir(), "git", "pkg", "cnlplib", "interfaces", "cnlplib-py", "src")),
                )
                script = joinpath(@__DIR__, "cnlplib_check.py")
                # `python3` on unix, `python` on Windows — probe for one that both
                # exists and has numpy, rather than assuming either.
                py = nothing
                for cand in ("python3", "python")
                    ok = try
                        success(pipeline(`$cand -c "import numpy"`; stdout = devnull, stderr = devnull))
                    catch
                        false
                    end
                    ok && (py = cand; break)
                end

                # Both forms go through the same script: the bundled library and
                # the unbundled single file, which Python loads as-is.
                flatlib = joinpath(
                    OUT, "flat", "libflat." * Base.BinaryPlatforms.platform_dlext()
                )
                pylibs = [(r.libpath, r.prefix)]
                isfile(flatlib) && push!(pylibs, (flatlib, "flat"))
                if py === nothing || !isdir(pysrc)
                    @info "skipping the Python leg" python = py pysrc_exists = isdir(pysrc)
                    @test_skip false
                else
                    for (pylib, pyprefix) in pylibs
                        N = 12
                        outfile = joinpath(mktempdir(), "py.txt")
                        env = copy(ENV)
                        sep = Sys.iswindows() ? ";" : ":"     # PATH separator, not ':' everywhere
                        env["PYTHONPATH"] =
                            pysrc * (haskey(env, "PYTHONPATH") ? sep * env["PYTHONPATH"] : "")
                        # an unbundled library on Windows imports this Julia's libjulia.dll
                        # (cnlplib_check.py adds this directory to Python's DLL search)
                        env["JULIA_BINDIR"] = Sys.BINDIR
                        run(setenv(`$py $script $(pylib) $(pyprefix) $N $outfile`, env))

                        vals = Dict{String, Vector{Float64}}()
                        for line in eachline(outfile)
                            parts = split(line)
                            vals[parts[1]] = parse.(Float64, parts[2:end])
                        end

                        ref = ExaModel(build(), N)
                        x = collect(range(0.5, 3.0; length = N))
                        y = collect(range(-1.0, 1.0; length = N - 1))

                        @test only(vals["nvar"]) == ref.meta.nvar
                        @test only(vals["ncon"]) == ref.meta.ncon
                        @test only(vals["nnzj"]) == ref.meta.nnzj
                        @test only(vals["nnzh"]) == ref.meta.nnzh
                        @test vals["x0"] ≈ ref.meta.x0
                        @test vals["lvar"] ≈ ref.meta.lvar
                        @test vals["uvar"] ≈ ref.meta.uvar
                        @test vals["lcon"] ≈ ref.meta.lcon
                        @test vals["ucon"] ≈ ref.meta.ucon
                        @test only(vals["obj"]) ≈ NLPModels.obj(ref, x)
                        @test vals["grad"] ≈ NLPModels.grad(ref, x)
                        @test vals["cons"] ≈ NLPModels.cons(ref, x)

                        jr, jc = NLPModels.jac_structure(ref)
                        @test Int.(vals["jac_rows"]) == jr
                        @test Int.(vals["jac_cols"]) == jc
                        @test vals["jac"] ≈ NLPModels.jac_coord(ref, x)

                        hr, hc = NLPModels.hess_structure(ref)
                        @test Int.(vals["hess_rows"]) == hr
                        @test Int.(vals["hess_cols"]) == hc
                        @test vals["hess"] ≈ NLPModels.hess_coord(ref, x, y; obj_weight = 0.5)
                    end
                end
            end

            @testset "the Python consumer drives the builder" begin
                # Same probing as the leg above; additionally needs the structured
                # library the builder testset compiled.
                pysrc = get(
                    ENV, "CNLPLIB_PY",
                    get(ENV, "CNLPMODELS_PY", joinpath(homedir(), "git", "pkg", "cnlplib", "interfaces", "cnlplib-py", "src")),
                )
                py = nothing
                for cand in ("python3", "python")
                    ok = try
                        success(pipeline(`$cand -c "import numpy"`; stdout = devnull, stderr = devnull))
                    catch
                        false
                    end
                    ok && (py = cand; break)
                end
                slibpath = joinpath(
                    OUT, "structs", "libstructs." * Base.BinaryPlatforms.platform_dlext(),
                )
                if py === nothing || !isdir(pysrc) || !isfile(slibpath)
                    @info "skipping the Python builder leg" python = py lib = isfile(slibpath)
                    @test_skip false
                else
                    script = joinpath(@__DIR__, "builder_check.py")
                    outfile = joinpath(mktempdir(), "py.txt")
                    env = copy(ENV)
                    sep = Sys.iswindows() ? ";" : ":"
                    env["PYTHONPATH"] =
                        pysrc * (haskey(env, "PYTHONPATH") ? sep * env["PYTHONPATH"] : "")
                    run(setenv(`$py $script $slibpath structm $S_N $outfile`, env))

                    vals = Dict{String, Vector{Float64}}()
                    for line in eachline(outfile)
                        parts = split(line)
                        vals[parts[1]] = parse.(Float64, parts[2:end])
                    end
                    # The script's inputs mirror S_V0/S_LO/S_TAB — the reference
                    # is the same in-Julia model the in-process leg checked.
                    ref = ExaModel(sbuild(), S_N, (v0 = S_V0, lo = S_LO), S_TAB)
                    x = collect(range(0.5, 3.0; length = S_N))
                    @test only(vals["nvar"]) == ref.meta.nvar
                    @test only(vals["ncon"]) == ref.meta.ncon
                    @test only(vals["obj"]) ≈ NLPModels.obj(ref, x)
                    @test vals["grad"] ≈ NLPModels.grad(ref, x)
                    @test vals["cons"] ≈ NLPModels.cons(ref, x)
                end
            end

            @testset "solving through the library agrees with solving in Julia" begin
                N = 20
                m = CNLPLib.CNLPModel(lib, N; prefix = r.prefix)
                ref = ExaModel(build(), N)

                res = NLPModelsIpopt.ipopt(m; print_level = 0)
                ref_res = NLPModelsIpopt.ipopt(ref; print_level = 0)

                @test res.status == ref_res.status
                @test res.objective ≈ ref_res.objective atol = 1.0e-6
                @test res.solution ≈ ref_res.solution atol = 1.0e-5
                # x[i] = 2 satisfies x[i] + x[i+1] = 4 >= 3, so the constraint is
                # inactive and the unconstrained optimum stands.
                @test res.objective ≈ 0.0 atol = 1.0e-6
                @test res.solution ≈ fill(2.0, N) atol = 1.0e-5
            end

            # An oracle's callbacks are Julia functions the library carries. On the host they are
            # called like any other code; on the device tier there is no kernel form of them, so
            # the device callbacks copy x to the host and evaluate there.
            @testset "a model with an oracle compiles, host and device" begin
                c = ExaCore(Float64; concrete = Val(true))
                @add_var(c, x, 3; start = [0.5, -0.3, 1.2])
                @add_obj(c, x[i]^2 for i in 1:3)
                c = objective(
                    c, ScalarNonlinearOracle(;
                        nvar = 3, f = RecipeKernels.oracle_f, grad! = RecipeKernels.oracle_grad!,
                        hess! = RecipeKernels.oracle_hess!, hess_rows = [1, 2, 3], hess_cols = [1, 2, 2],
                        adapt = Val(true),
                    )
                )
                ref = ExaModel(c)
                x = [0.3, -0.7, 1.9]; y = Float64[]
                # The device leg needs a CUDA GPU and CUDACore, GPUCompiler and CUDA in the
                # environment; set EXAMODELSCOMPILER_TEST_CUDA=1 to run it.
                cuda = get(ENV, "EXAMODELSCOMPILER_TEST_CUDA", "") == "1"
                cuda && @eval Main using CUDACore, GPUCompiler, CUDA
                # loaded just above, so the extension's methods are newer than this function
                r = Base.invokelatest(compile_library, joinpath(OUT, "orc"), :orc => c; device = cuda ? :cuda : :cpu, INPROC...)
                lib = CNLPLib.load(r.libpath)
                h = CNLPLib.CNLPModel(lib; prefix = "orc")
                @test NLPModels.obj(h, x) ≈ NLPModels.obj(ref, x)
                @test NLPModels.grad(h, x) ≈ NLPModels.grad(ref, x)
                @test NLPModels.hess_coord(h, x, y) ≈ NLPModels.hess_coord(ref, x, y)
                if cuda
                    CUDA = Base.invokelatest(getglobal, Main, :CUDA)
                    il = Base.invokelatest
                    d = il(CNLPLib.CNLPModel, lib; prefix = "orc", device = :cuda)
                    X = il(CUDA.CuArray, x)
                    @test il(NLPModels.obj, d, X) ≈ NLPModels.obj(ref, x)
                    @test il(Array, il(NLPModels.grad, d, X)) ≈ NLPModels.grad(ref, x)
                    @test il(Array, il(NLPModels.hess_coord, d, X, il(CUDA.CuArray, y))) ≈ NLPModels.hess_coord(ref, x, y)
                end
            end

            # The device tier sums in a fixed order: repeated obj / grad / cons calls on the same x
            # give one result bit for bit, equal to the host callbacks of the same library. The model
            # reaches every summation path: a large objective (the two-pass tree) with x[1] in every
            # term (the gradient's Seg, about 2 slots per variable: one thread per segment), two rows
            # augmented with N terms each (a block per segment), R rows augmented with 32 terms each
            # (32 threads per segment) and N - 1 rows of one term (the in-place k_con path).
            # `seg_path` is asserted for each, so a threshold change that moves a case off its path
            # fails here. Needs CUDA, as the oracle testset above.
            if get(ENV, "EXAMODELSCOMPILER_TEST_CUDA", "") == "1"
                @testset "device = :cuda, deterministic obj, grad and cons" begin
                    @eval Main using CUDACore, GPUCompiler, CUDA
                    il = Base.invokelatest
                    CUDA = il(getglobal, Main, :CUDA)
                    function dbuild(cn = ExaCore(nargs = Val(1)))
                        c, n = cn
                        @add_var(c, x, n; start = 1.0)
                        @add_obj(c, (x[i] - 2.0)^2 + 0.5 * x[1] * x[i] for i in 1:n)
                        @add_con(c, g, x[1] - x[2] for k in 1:2; lcon = -1.0e9, ucon = 1.0e9)
                        @add_con!(c, g, 1 => x[i]^2 / i for i in 1:n)
                        @add_con!(c, g, 2 => 1.0e3 * sin(x[i]) for i in 1:n)
                        @add_con(c, x[i] + x[i + 1] for i in 1:(n - 1); lcon = -10.0, ucon = 10.0)
                        @add_con(c, h, x[1] for k in 1:R; lcon = -1.0e9, ucon = 1.0e9)
                        @add_con!(c, h, k => sin(x[32 * (k - 1) + j]) for k in 1:R, j in 1:32)
                        return c
                    end
                    N = 50_000
                    R = 500
                    # the constraint blocks' row programs, as the library builds them, and their paths
                    ref = ExaModel(dbuild(), N)
                    paths = map(ref.cons) do b
                        rows = [ExaModels.offset0(b.f, b.itr, i, ExaModels._constraint_dims(b)) for i in 1:length(b.itr)]
                        allunique(rows) ? :direct : ExaModelsCompiler.seg_path(length(rows), length(unique(rows)))
                    end
                    @test count(==(:direct), paths) == 3
                    @test count(==(:block), paths) == 2
                    @test count(==(:warp), paths) == 1
                    @test ExaModelsCompiler.seg_path(2N, N) == :thread     # the gradient: x[i] and x[1] per term
                    r = il(compile_library, joinpath(OUT, "det"), dbuild(), N; device = :cuda, bundle = true)
                    lib = CNLPLib.load(r.libpath)
                    h = il(CNLPLib.CNLPModel, lib, N; prefix = r.prefix)
                    d = il(CNLPLib.CNLPModel, lib, N; prefix = r.prefix, device = :cuda)
                    x = 1.0 .+ sin.(1:N)
                    X = il(CUDA.CuArray, x)
                    o = [il(NLPModels.obj, d, X) for _ in 1:10]
                    g = [il(Array, il(NLPModels.grad, d, X)) for _ in 1:10]
                    cv = [il(Array, il(NLPModels.cons, d, X)) for _ in 1:10]
                    @test length(unique(o)) == 1
                    @test length(unique(g)) == 1
                    @test length(unique(cv)) == 1
                    @test o[1] ≈ NLPModels.obj(h, x) rtol = 1.0e-12
                    @test g[1] ≈ NLPModels.grad(h, x) rtol = 1.0e-12
                    @test cv[1] ≈ NLPModels.cons(h, x) rtol = 1.0e-12
                end
            end

            # The AMD device tier: kernels shipped as bitcode, compiled through comgr on first
            # use into a fresh cache. Needs an AMD GPU and AMDGPU, GPUCompiler in the environment;
            # set EXAMODELSCOMPILER_TEST_AMDGPU=1 to run it. CNLPLib has no AMD backend, so the
            # device callbacks are called directly, on ROCArray pointers.
            if get(ENV, "EXAMODELSCOMPILER_TEST_AMDGPU", "") == "1"
                @testset "device = :amdgpu, every device callback against the model" begin
                    @eval Main using AMDGPU, GPUCompiler
                    il = Base.invokelatest
                    AMDGPU = Base.invokelatest(getglobal, Main, :AMDGPU)
                    N = 50
                    r = il(compile_library, joinpath(OUT, "amd"), build(), N; device = :amdgpu, INPROC...)
                    lib = CNLPLib.load(r.libpath)
                    h = CNLPLib.CNLPModel(lib, N; prefix = r.prefix)
                    ref = ExaModel(build(), N)
                    sym(s) = CNLPLib.Libdl.dlsym(lib.handle, Symbol(r.prefix, "_", s))
                    ptr(a) = reinterpret(Ptr{Cdouble}, UInt(il(pointer, a)))
                    n, m = ref.meta.nvar, ref.meta.ncon
                    x = 1.0 .+ 0.1 .* sin.(1:n); y = cos.(1:m)
                    cache = mktempdir()
                    withenv("EXAMODELS_KERNEL_CACHE" => cache) do
                        @test ccall(sym(:device), Int64, (Int64,), h.id) == 2
                        X = il(AMDGPU.ROCArray, x); Y = il(AMDGPU.ROCArray, y)
                        o = Ref(0.0)
                        @test ccall(sym(:obj_d), Int64, (Int64, Ptr{Cdouble}, Ptr{Cdouble}), h.id, ptr(X), o) == 0
                        @test o[] ≈ NLPModels.obj(ref, x)
                        for (cb, len, val) in (
                                (:grad_d, n, NLPModels.grad(ref, x)), (:cons_d, m, NLPModels.cons(ref, x)),
                                (:jac_d, ref.meta.nnzj, NLPModels.jac_coord(ref, x)),
                            )
                            V = il(AMDGPU.zeros, Float64, len)
                            @test ccall(sym(cb), Int64, (Int64, Ptr{Cdouble}, Ptr{Cdouble}), h.id, ptr(X), ptr(V)) == 0
                            @test il(Array, V) ≈ val
                        end
                        V = il(AMDGPU.zeros, Float64, ref.meta.nnzh)
                        @test ccall(
                            sym(:hess_d), Int64, (Int64, Ptr{Cdouble}, Ptr{Cdouble}, Cdouble, Ptr{Cdouble}),
                            h.id, ptr(X), ptr(Y), 0.5, ptr(V)
                        ) == 0
                        @test il(Array, V) ≈ NLPModels.hess_coord(ref, x, y; obj_weight = 0.5)
                    end
                    # the code objects went into the cache, one per kernel used
                    @test !isempty(readdir(cache))
                end
            end
        end
    end

end # module

ExaModelsCompilerTest.runtests()
