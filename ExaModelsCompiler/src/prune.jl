# Removing the libraries a bundle carries but never loads.
#
# JuliaC bundles the shared libraries of every standard library in the app's manifest.
# ExaModels brings in LinearAlgebra and SparseArrays through NLPModels, so a bundle carries
# OpenBLAS, libblastrampoline and SuiteSparse, and a model package may bring in the download
# stack (libcurl, OpenSSL, libssh2), whether or not the compiled code calls any of them. From
# Julia 1.14 these libraries are opened on first use, so a library that never calls them never
# opens them. (On 1.13 their packages open them when the runtime starts.)
#
# Which libraries are unused is measured: a small C program loads the library in a new process,
# instantiates every model from its example, calls every CPU callback once, and reports the files
# the process mapped. Bundled libraries it did not map are removed, except the runtime's own
# libraries, which are always kept. The measurement covers the library's code only when every
# model is instantiated from an integer or a path and has no writers, readers or reports, so in
# every other case nothing is removed.

const _PROBE_C = raw"""
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
typedef int64_t I;
static void *L;
static void *sym(const char *p, const char *n) {
    char b[512];
    snprintf(b, sizeof b, "%s_%s", p, n);
    void *f = dlsym(L, b);
    if (!f) { fprintf(stderr, "missing symbol %s\n", b); exit(3); }
    return f;
}
static double *vec(I n) { return calloc(n > 0 ? n : 1, sizeof(double)); }
static I *ivec(I n) { return calloc(n > 0 ? n : 1, sizeof(I)); }
#define CHECK(call) do { if ((call) != 0) { fprintf(stderr, "%s failed for %s\n", #call, p); return 5; } } while (0)
/* argv: library, then (prefix, kind, value) per model; kind is n (P_new) or s (P_new_str) */
int main(int argc, char **argv) {
    L = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!L) { fprintf(stderr, "%s\n", dlerror()); return 2; }
    for (int k = 2; k + 2 < argc; k += 3) {
        const char *p = argv[k], *kind = argv[k + 1], *v = argv[k + 2];
        I id = kind[0] == 's' ? ((I (*)(const char *))sym(p, "new_str"))(v)
                              : ((I (*)(I))sym(p, "new"))(atoll(v));
        if (id <= 0) { fprintf(stderr, "could not instantiate %s\n", p); return 4; }
        I nv = ((I (*)(I))sym(p, "nvar"))(id), nc = ((I (*)(I))sym(p, "ncon"))(id);
        I nj = ((I (*)(I))sym(p, "nnzj"))(id), nh = ((I (*)(I))sym(p, "nnzh"))(id);
        double *x = vec(nv), *lv = vec(nv), *uv = vec(nv), *lc = vec(nc), *uc = vec(nc);
        double *g = vec(nv), *c = vec(nc), *J = vec(nj), *H = vec(nh), *y = vec(nc), f = 0;
        I *jr = ivec(nj), *jc = ivec(nj), *hr = ivec(nh), *hc = ivec(nh);
        for (I i = 0; i < nc; i++) y[i] = 1.0;
        typedef I (*E)(I, const double *, double *);
        CHECK(((I (*)(I, double *, double *, double *, double *, double *))sym(p, "meta"))(id, x, lv, uv, lc, uc));
        CHECK(((E)sym(p, "obj"))(id, x, &f));
        CHECK(((E)sym(p, "grad"))(id, x, g));
        CHECK(((E)sym(p, "cons"))(id, x, c));
        CHECK(((I (*)(I, I *, I *))sym(p, "jac_structure"))(id, jr, jc));
        CHECK(((E)sym(p, "jac"))(id, x, J));
        CHECK(((I (*)(I, I *, I *))sym(p, "hess_structure"))(id, hr, hc));
        CHECK(((I (*)(I, const double *, const double *, double, double *))sym(p, "hess"))(id, x, y, 1.0, H));
    }
    FILE *m = fopen("/proc/self/maps", "r");
    if (!m) return 6;
    char line[4096];
    while (fgets(line, sizeof line, m)) {
        char *path = strchr(line, '/');
        if (path) fputs(path, stdout);
    }
    fclose(m);
    return 0;
}
"""

# Why a bundle is not pruned, or `nothing` when the measurement covers it.
function _prune_skip_reason(specs)
    Sys.islinux() || return "the check reads /proc and runs on Linux only"
    isdefined(Base, :Linking) && isdefined(Base.Linking, :runtime_libraries) ||
        return "Julia $(VERSION) opens the standard libraries' libraries at startup"
    for s in specs
        isempty(s.writers) && isempty(s.readers) && s.report_instance === nothing &&
            s.report_solution === nothing ||
            return "`$(s.prefix)` has writers, readers or reports, which the check does not call"
        _probe_args(s) === nothing &&
            return "`$(s.prefix)` is instantiated through the builder, which the check does not call"
    end
    return nothing
end

# How the check instantiates a model: (kind, value), or `nothing` when it cannot.
_probe_args(s::ModelSpec) = _probe_args(s.field, s)
_probe_args(::FixedModel, s) = ("n", "0")
_probe_args(f::UserArgs{:str}, s) = ("s", String(f.example))
_probe_args(f::UserArgs{:int}, s) = ("n", string(Int(f.example)))
_probe_args(::Union{Nothing, Symbol}, s) =
    ("n", string(Int(s.arg isa NamedTuple ? only(values(s.arg)) : s.arg)))
_probe_args(::Any, s) = nothing

# The files a new process maps after loading `libpath` and exercising every model.
function _probe_mapped(libpath, specs)
    dir = mktempdir()
    src, exe = joinpath(dir, "probe.c"), joinpath(dir, "probe")
    write(src, _PROBE_C)
    run(`$(JuliaC.get_compiler_cmd()) -O1 -o $exe $src -ldl`)
    args = String[]
    for s in specs
        append!(args, (s.prefix, _probe_args(s)...))
    end
    out = IOBuffer()
    err = IOBuffer()
    p = run(pipeline(ignorestatus(`$exe $libpath $args`); stdout = out, stderr = err))
    success(p) || error("the check exited with status $(p.exitcode): $(String(take!(err)))")
    return Set(realpath(l) for l in eachline(seekstart(out)) if isfile(l))
end

function _prune_bundle(r, specs, verbose)
    why = _prune_skip_reason(specs)
    if why !== nothing
        verbose && @info "compile_library: bundle not pruned" reason = why
        return nothing
    end
    libdir = joinpath(r.outdir, "lib", "julia")
    isdir(libdir) || return nothing
    mapped = try
        _probe_mapped(r.libpath, specs)
    catch err
        @warn "compile_library: could not check which bundled libraries are used; keeping all of them" exception = err
        return nothing
    end
    # A positive control: the check must have mapped the library itself, or it measured nothing.
    realpath(r.libpath) in mapped || begin
        @warn "compile_library: the check did not load $(r.libpath); keeping every bundled library"
        return nothing
    end
    components = filter(!=(:codegen), Base.Linking.DEFAULT_COMPONENTS)
    runtime = Set(basename.(Base.Linking.runtime_libraries(; optional_components = components)))
    removed = String[]
    nbytes = 0
    for name in readdir(libdir)
        path = joinpath(libdir, name)
        isfile(path) || continue                      # directories, dangling links
        real = realpath(path)
        (real in mapped || name in runtime || basename(real) in runtime) && continue
        islink(path) || (nbytes += filesize(path))
        push!(removed, name)
    end
    # Links first, then their targets, so no link is left dangling mid-way.
    for name in sort(removed; by = n -> !islink(joinpath(libdir, n)))
        rm(joinpath(libdir, name))
    end
    verbose && @info "compile_library: removed bundled libraries the library does not load" n =
        length(removed) MiB = round(nbytes / 2^20; digits = 1) removed
    return nothing
end
