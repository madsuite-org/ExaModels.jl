# The plans of `src/reductions.jl`: host-only index data that fixes the order of every sum.

# the terms of range g of workgroup-summed terms, and the segments, each exactly once
function check_segplan(ptr)
    p = ExaModels.SegPlan(ptr)
    nseg = length(ptr) - 1
    @test sort(vcat(p.short, p.long)) == 1:nseg
    @test all(s -> ptr[s + 1] - ptr[s] <= ExaModels.SHORTROW, p.short)
    @test all(s -> ptr[s + 1] - ptr[s] > ExaModels.SHORTROW, p.long)
    for (r, s) in enumerate(p.long)
        gs = p.kptr[r]:(p.kptr[r + 1] - 1)
        @test 1 <= length(gs) <= ExaModels.MAXGROUPS
        @test reduce(vcat, [p.gstart[g]:p.gstop[g] for g in gs]) == ptr[s]:(ptr[s + 1] - 1)
    end
    @test p.kptr[end] == length(p.gstart) + 1 == length(p.gstop) + 1
    return p
end

# the constraint values of the host model `m` at `x`, with the shared rows summed by the plan
function cons_by_plan(m, x)
    p = ExaModels.RowPlan(m.cons)
    y = zeros(m.meta.ncon)
    partial = fill(NaN, p.n)
    for (b, con) in zip(p.blocks, m.cons)
        term(t) = con.f(con.itr[t], x, m.θ)
        if b === nothing || isempty(b.perm)
            for t in 1:length(con.itr)
                con isa ExaModels.Constraint || continue
                y[ExaModels.offset0(con, t)] = term(t)
            end
        end
        b === nothing && continue
        isempty(b.perm) || @test sort(b.perm) == 1:length(con.itr)
        for i in 1:b.nshort
            partial[b.poff + i] = term(b.perm[i])
        end
        for g in eachindex(b.gstart)
            partial[b.poff + b.nshort + g] = sum(t -> term(b.perm[t]), b.gstart[g]:b.gstop[g])
        end
    end
    @test !any(isnan, partial)      # every partial sum belongs to one block
    y[p.reset] .= 0
    for r in eachindex(p.rows)
        y[p.rows[r]] += sum(partial[p.perm[p.ptr[r]:(p.ptr[r + 1] - 1)]])
    end
    return y
end

function plans()
    return @testset "plans" begin
        @testset "segments" begin
            n = ExaModels.SHORTROW
            p = check_segplan([1, 1, 2, 2 + n, 3 + 2n, 4 + 3n])       # empty, 1, n, n + 1, n + 1
            @test p.short == [1, 2, 3] && p.long == [4, 5]
            @test isempty(check_segplan([1]).ptr[2:end])
            # a segment longer than MAXGROUPS workgroups: more terms per range, not more ranges
            big = ExaModels.GROUPSIZE * ExaModels.MAXGROUPS + 1
            p = check_segplan([1, 1 + big])
            @test length(p.gstart) <= ExaModels.MAXGROUPS
            @test p.gstop[1] - p.gstart[1] + 1 == ExaModels.GROUPSIZE + 1
        end
        @testset "gradient slots have one order" begin
            slots = [(1 + (7k) % 5, k) for k in 1:200]
            ref = sort(slots)
            @test sort(slots; lt = ExaModels._slot_lt) == ref
            @test sort(reverse(slots); lt = ExaModels._slot_lt, alg = QuickSort) == ref
        end
        @testset "objective" begin
            block(n) = (; itr = 1:n)
            p = ExaModels.ObjPlan((block(1), block(0), block(ExaModels.GROUPSIZE + 1), block(5)))
            @test p.poff == (0, 1, 1, 3) && p.n == 4
            long = ExaModels.ObjPlan(ntuple(_ -> block(5), 40))       # walked by loop
            @test long.poff == 0:39 && long.n == 40
            @test ExaModels.ObjPlan(()).n == 0
        end
        @testset "constraint rows: $name" for (name, m) in (
                ("uneven augmentations", model(nothing)), ("a long row", long_row(nothing)),
                ("blocks that share rows", shared_rows(nothing)), ("two such blocks", shared_family(nothing)),
            )
            x = m.meta.x0 .+ 0.01 .* sin.(1:m.meta.nvar)
            @test cons_by_plan(m, x) ≈ cons(m, x)
            p, q = ExaModels.RowPlan(m.cons), ExaModels.RowPlan(m.cons)
            @test all(f -> getfield(p, f) == getfield(q, f), (:n, :perm, :ptr, :rows, :reset))
        end
    end
end
