using ComponentArrays
using OffsetArrays: OffsetArray
using StaticArrays: SMatrix, SVector
using Test

@testset "ComponentVector merge" begin
    function merge_with_axis_check(inputs...)
        merged = merge(inputs...)
        expected = ComponentVector(merge(map(NamedTuple, inputs)...))
        @test getaxes(merged) == getaxes(expected)
        return merged
    end

    @testset "Replace a whole nested component" begin
        left = ComponentVector(a = (u = 1, v = 2))
        right = ComponentVector(a = (u = 5, w = 7))
        merged = merge_with_axis_check(left, right)
        @test keys(merged) == (:a,)
        @test NamedTuple(merged.a) == NamedTuple(right.a) == (u = 5, w = 7)
        @test size(merged.a) == size(right.a)
        @test getdata(merged) == [5, 7]
        @test getaxes(merged) == (Axis(a = ViewAxis(1:2, (u = 1, w = 2))),)
    end

    @testset "Resize an existing component" begin
        left = ComponentVector(a = 1, tail = 9, nested = (x = 10, y = 11))
        right = ComponentVector(a = (u = 5.0, v = 6.0), fresh = 8)
        merged = merge_with_axis_check(left, right)
        @test keys(merged) == (:a, :tail, :nested, :fresh)
        @test NamedTuple(merged.a) == (u = 5.0, v = 6.0)
        @test merged.tail === Float64(left.tail) === 9.0
        @test NamedTuple(merged.nested) == NamedTuple(left.nested) == (x = 10.0, y = 11.0)
        @test size(merged.nested) == size(left.nested)
        @test merged.fresh === right.fresh === 8.0
        @test eltype(merged) === Float64
        @test getdata(merged) == [5.0, 6.0, 9.0, 10.0, 11.0, 8.0]
        @test getaxes(merged) == (
            Axis(
                a = ViewAxis(1:2, (u = 1, v = 2)), tail = 3,
                nested = ViewAxis(4:5, (x = 1, y = 2)), fresh = 6
            ),
        )
    end

    @testset "Append shaped and partitioned components" begin
        left = ComponentVector(a = 1)
        right = ComponentVector(
            matrix = [2 4; 3 5], parts = [(x = 6, y = 7), (x = 8, y = 9)]
        )
        merged = merge_with_axis_check(left, right)
        @test keys(merged) == (:a, :matrix, :parts)
        @test merged.a === left.a
        @test merged.matrix == right.matrix == [2 4; 3 5]
        @test size(merged.matrix) == size(right.matrix) == (2, 2)
        @test size(merged.parts) == size(right.parts) == (2,)
        @test NamedTuple(merged.parts[1]) == NamedTuple(right.parts[1]) == (x = 6, y = 7)
        @test NamedTuple(merged.parts[2]) == NamedTuple(right.parts[2]) == (x = 8, y = 9)
        @test getdata(merged) == collect(1:9)
        @test getaxes(merged) == (
            Axis(
                a = 1, matrix = ViewAxis(2:5, ShapedAxis((2, 2))),
                parts = ViewAxis(6:9, PartitionedAxis(2, (x = 1, y = 2)))
            ),
        )
    end

    @testset "Preserve scalar and single-element array selections" begin
        shape = Shaped1DAxis((1,))
        scalars = (1, Int32(1), UInt(1))
        for index in (scalars..., map(i -> ViewAxis(i, shape), scalars)...)
            right = ComponentVector([42], Axis(a = index))
            left = ComponentVector(prefix = 7)
            merged = merge_with_axis_check(left, right)
            @test merged.prefix === left.prefix
            @test right.a === 42
            @test merged.a === right.a === 42
            @test getaxes(merged) == (Axis(prefix = 1, a = 2),)
        end
        for index in (CartesianIndex(1), ViewAxis(CartesianIndex(1), shape))
            right = ComponentVector([42], Axis(a = index))
            @test right.a === 42
            @test_throws ArgumentError merge(ComponentVector(prefix = 7), right)
        end
        right = ComponentVector(a = [42])
        merged = merge_with_axis_check(ComponentVector(prefix = 7), right)
        @test merged.a == right.a == [42]
        @test size(merged.a) == size(right.a) == (1,)
    end

    @testset "Rebase nested axes on offset backing data" begin
        data = OffsetArray([42, 43], 0:1)
        right = ComponentVector(
            data, Axis(nested = ViewAxis(Base.Slice(axes(data, 1)), (x = 0, y = 1)))
        )
        left = ComponentVector(prefix = 7)
        merged = merge_with_axis_check(left, right)
        @test merged.prefix === left.prefix
        @test size(merged.nested) == size(right.nested) == (2,)
        @test right.nested.x === 42
        @test right.nested.y === 43
        @test merged.nested.x === right.nested.x
        @test merged.nested.y === right.nested.y
        @test getaxes(merged) == (Axis(prefix = 1, nested = ViewAxis(2:3, (x = 1, y = 2))),)
    end

    @testset "Merge named slices on range and view backing data" begin
        for data in (11:14, view([10, 11, 12, 13, 14], 2:5))
            @testset "$(typeof(data))" begin
                x = ComponentVector(data, Axis(n = ViewAxis(Base.Slice(2:3), (x = 2, y = 1))))
                @test NamedTuple(x.n) == (x = 13, y = 12)
                merged = merge(ComponentVector(prefix = 7), x)
                @test NamedTuple(merged.n) == (x = 13, y = 12)
                @test getdata(merged) == [7, 13, 12]
                @test getaxes(merged) == (Axis(prefix = 1, n = ViewAxis(2:3, (x = 1, y = 2))),)
            end
        end
    end

    @testset "Contiguous equivalents of nested gathers on offset data" begin
        data = OffsetArray([41, 42, 42, 43, 44, 41, 42, 43, 44], -1:7)
        right = ComponentVector(
            data, Axis(
                nested = ViewAxis(
                    Base.Slice(axes(data, 1)),
                    (
                        inner = ViewAxis(Base.Slice(-1:0), (x = -1, y = 0)),
                        reversed = 3:-2:1,
                        matrix = ViewAxis(reshape(4:7, 2, 2), ShapedAxis((2, 2))),
                    )
                )
            )
        )
        @test_throws ArgumentError merge(ComponentVector(prefix = 7), right)
        canonical = ComponentVector(nested = (inner = (x = 41, y = 42), reversed = [44, 42], matrix = [41 43; 42 44]))
        merged = merge_with_axis_check(ComponentVector(prefix = 7), canonical)
        @test size(merged.nested) == (8,)
        @test size(merged.nested.inner) == size(right.nested.inner)
        @test merged.nested.inner.x === right.nested.inner.x === 41
        @test merged.nested.inner.y === right.nested.inner.y === 42
        @test merged.nested.reversed == right.nested.reversed == [44, 42]
        @test size(merged.nested.reversed) == size(right.nested.reversed) == (2,)
        @test merged.nested.matrix == right.nested.matrix == [41 43; 42 44]
        @test size(merged.nested.matrix) == size(right.nested.matrix) == (2, 2)
    end

    @testset "Reject nested masks and index vectors" begin
        values = [10, 20, 30, 40, 50]
        mask = SVector(true, false, true, true, false)
        for (data, selector) in ((values, mask), (OffsetArray(values, 0:4), OffsetArray(mask, 0:4)))
            @testset "Boolean mask with first index $(firstindex(data))" begin
                right = ComponentVector(
                    data, Axis(
                        nested = ViewAxis(
                            Base.Slice(axes(data, 1)), (picked = ViewAxis(selector, (x = 1, y = 3)),)
                        )
                    )
                )
                @test right.nested.picked.x === 10
                @test right.nested.picked.y === 40
                @test_throws ArgumentError merge(ComponentVector(prefix = 7), right)
                canonical = ComponentVector(nested = (picked = (x = 10, y = 40),))
                merged = merge_with_axis_check(ComponentVector(prefix = 7), canonical)
                @test size(merged.nested) == (2,)
                @test merged.nested.picked.x === right.nested.picked.x
                @test merged.nested.picked.y === right.nested.picked.y
                @test collect(merged.nested.picked) == [10, 40]
                mapped = only(getaxes(merged))[:nested].ax[:picked].idx
                @test mapped === 1:2
            end
        end

        for data in (values, OffsetArray(values, 0:4))
            @testset "Index vectors with first index $(firstindex(data))" begin
                origin = firstindex(data)
                right = ComponentVector(
                    data, Axis(
                        nested = ViewAxis(
                            Base.Slice(axes(data, 1)),
                            (
                                block = ViewAxis(SVector(origin + 1, origin + 2), Shaped1DAxis((2,))),
                                picked = ViewAxis(
                                    SVector(origin + 4, origin + 1, origin, origin), (x = 1, y = 3)
                                ),
                            )
                        )
                    )
                )
                @test_throws ArgumentError merge(ComponentVector(prefix = 7), right)
                canonical = ComponentVector(nested = (block = [20, 30], picked = (x = 50, y = 10)))
                merged = merge_with_axis_check(ComponentVector(prefix = 7), canonical)
                @test size(merged.nested) == (4,)
                @test merged.nested.block == right.nested.block == [20, 30]
                @test merged.nested.picked.x === right.nested.picked.x === 50
                @test merged.nested.picked.y === right.nested.picked.y === 10
                @test collect(merged.nested.picked) == [50, 10]
                axis = only(getaxes(merged))[:nested].ax
                @test axis[:block].idx === 1:2
                mapped = axis[:picked].idx
                @test mapped === 3:4
            end
        end
    end

    @testset "Empty inputs" begin
        empty = ComponentVector(Float64[], (FlatAxis(),))
        vector = ComponentVector(a = 2)
        @test merge_with_axis_check(empty) === empty
        for merged in (merge_with_axis_check(empty, vector), merge_with_axis_check(vector, empty))
            @test NamedTuple(merged) === (a = 2.0,)
            @test merged.a === Float64(vector.a)
            @test getdata(merged) == [2.0]
            @test getaxes(merged) == (Axis(a = 1),)
        end
        merged = merge_with_axis_check(ComponentVector{Int}(), empty)
        @test merged isa ComponentVector{Float64}
        @test isempty(getdata(merged))
        @test keys(merged) == ()
        @test getaxes(merged) == (Axis(),)
    end

    @testset "Reject nonempty unnamed inputs" begin
        unnamed = ComponentVector([11, 22], (FlatAxis(),))
        named = ComponentVector(a = 3)
        @test_throws ArgumentError merge(unnamed)
        @test_throws ArgumentError merge(unnamed, named)
        @test_throws ArgumentError merge(named, unnamed)
        @test_throws ArgumentError merge(unnamed, unnamed)
        @test_throws ArgumentError merge(named, named, unnamed)
    end

    @testset "Promote all combinations of empty element types" begin
        empties = (
            ComponentVector(view(Any[], 1:0), (FlatAxis(),)),
            ComponentVector{Int}(),
            ComponentVector{Float64}(),
        )
        for arity in 2:3, inputs in Iterators.product(ntuple(_ -> empties, arity)...)
            merged = merge_with_axis_check(inputs...)
            T = promote_type(map(eltype, inputs)...)
            @test merged isa ComponentVector{T}
            @test getdata(merged) isa Vector{T}
            @test isempty(merged)
            @test getaxes(merged) == (FlatAxis(),)
        end
    end

    @testset "Three inputs" begin
        first = ComponentVector(a = 1, b = 2)
        second = ComponentVector(a = 3, c = 4)
        third = ComponentVector(a = 5, d = 6)
        @test NamedTuple(merge_with_axis_check(first, second, third)) == (a = 5, b = 2, c = 4, d = 6)
    end

    @testset "Four inputs" begin
        first = ComponentVector(a = 1, b = 2)
        second = ComponentVector(a = 3, c = 4)
        third = ComponentVector(a = 5, d = 6)
        fourth = ComponentVector(a = 7, e = 8)
        @test NamedTuple(merge_with_axis_check(first, second, third, fourth)) ==
            (a = 7, b = 2, c = 4, d = 6, e = 8)
    end

    @testset "Convert directly to the final promoted type" begin
        large = Int64(2)^53 + 1
        merged = merge_with_axis_check(
            ComponentVector(a = large), ComponentVector(b = 0.0),
            ComponentVector(c = big"0.0")
        )
        @test eltype(merged) === BigFloat
        @test NamedTuple(merged) == (a = BigFloat(large), b = big"0.0", c = big"0.0")
        @test NamedTuple(
            merge_with_axis_check(
                ComponentVector(a = -1), ComponentVector(b = UInt(2)), ComponentVector(c = 3.0)
            )
        ) === (a = -1.0, b = 2.0, c = 3.0)
    end

    @testset "KeepIndex on a contiguous equivalent of a stepped selection" begin
        x = ComponentVector(
            [11, 22, 33, 44],
            Axis(a = ViewAxis(1:4, (b = ViewAxis(4:-2:2, Shaped1DAxis((2,))), c = 1:2:3)))
        )
        @test x.a[KeepIndex(1:4)].b == [44, 22]
        @test_throws ArgumentError merge(x, ComponentVector(z = 9))
        merged = merge_with_axis_check(ComponentVector(a = (b = [44, 22], c = [11, 33])), ComponentVector(z = 9))
        @test merged.a[KeepIndex(1:4)].b == x.a.b == [44, 22]
        @test merged.a[KeepIndex(1:4)].c == x.a.c == [11, 33]
        @test getdata(merged) == [44, 22, 11, 33, 9]
    end

    @testset "vcat with a contiguous equivalent of a matrix gather" begin
        x = ComponentVector(
            [11, 22, 33, 44],
            Axis(matrix = ViewAxis(SMatrix{2, 2}(4, 2, 3, 1), ShapedAxis((2, 2))))
        )
        prefix = ComponentVector(prefix = 7)
        @test vcat(prefix, x).matrix == [44 33; 22 11]
        @test_throws ArgumentError merge(x, ComponentVector(z = 9))
        merged = merge_with_axis_check(ComponentVector(matrix = [44 33; 22 11]), ComponentVector(z = 9))
        @test vcat(prefix, merged).matrix == x.matrix == [44 33; 22 11]
        @test getaxes(merged) == (Axis(matrix = ViewAxis(1:4, ShapedAxis((2, 2))), z = 5),)
    end

    @testset "Preserve matrix partitions and empty named partitions" begin
        matrix_axis = PartitionedAxis(4, ShapedAxis((2, 2)))
        record_axis = PartitionedAxis(2, (x = 1, y = 2))
        right = ComponentVector(
            collect(1:8),
            Axis(blocks = ViewAxis(1:8, matrix_axis), empty_records = ViewAxis(9:8, record_axis))
        )
        left = ComponentVector(blocks = [99], prefix = 10)
        # NamedTuple construction drops shape-only partition metadata and empty record layouts.
        merged = merge(left, right)
        @test keys(merged) == (:blocks, :prefix, :empty_records)
        @test merged.prefix === 10
        @test length(merged.blocks) == length(right.blocks) == 2
        @test size(merged.blocks[1]) == size(right.blocks[1]) == (2, 2)
        @test merged.blocks[1] == right.blocks[1] == [1 3; 2 4]
        @test size(merged.blocks[2]) == size(right.blocks[2]) == (2, 2)
        @test merged.blocks[2] == right.blocks[2] == [5 7; 6 8]
        @test isempty(merged.empty_records)
        @test typeof(merged.empty_records).name === typeof(right.empty_records).name
        @test getaxes(merged) == (
            Axis(blocks = ViewAxis(1:8, matrix_axis), prefix = 9, empty_records = ViewAxis(10:9, record_axis)),
        )
        @test getdata(merged) == [1:8; 10]
    end

    @testset "Pack nested scalar slots by entries written" begin
        left = ComponentVector(["hello"], Axis(sub = ViewAxis(1:1, (label = 1,))))
        @test left.sub.label === "hello"
        @test_throws ArgumentError merge(left, ComponentVector(y = 2))
        numeric = ComponentVector(Any[42], Axis(sub = ViewAxis(1:1, (label = 1,))))
        merged = merge(numeric, ComponentVector(y = 2))
        @test merged.sub.label === 42
        @test merged.y === 2
        @test getdata(merged) == Any[42, 2]
        @test getaxes(merged) == (Axis(sub = ViewAxis(1:1, (label = 1,)), y = 2),)
    end

    @testset "Report the field and rejected layout" begin
        left = ComponentVector(prefix = 7)
        for (selector, reason) in (
                (ViewAxis(1:2, ShapedAxis((2, 2))), r"a.b.*shape.*width"),
                (3, r"a.b.*outside"),
                (ViewAxis(1:2, (only = 1,)), r"a.b.*cover"),
                (ViewAxis(1:2, ViewAxis(1:2, ShapedAxis((1, 2)))), r"a.b.*unsupported"),
            )
            source = ComponentVector([11, 22], Axis(a = ViewAxis(1:2, (b = selector,))))
            @test_throws ArgumentError merge(left, source)
            @test_throws reason merge(left, source)
        end
    end

    @testset "Named ViewAxis on a nested vector" begin
        record = ViewAxis(1:2, (x = 2, y = 1))
        source = ComponentVector([11, 22], Axis(a = ViewAxis(1:2, record)))
        @test (source.a.x, source.a.y) == (22, 11)
        result = merge_with_axis_check(ComponentVector(prefix = 7, a = 0), source)
        @test size(result.a) == (2,)
        @test (result.a.x, result.a.y) == (22, 11)
        @test getdata(result) == [7, 22, 11]
        @test result.a[KeepIndex(1:2)].x == 22
    end

    @testset "Named ViewAxis on partition records" begin
        record = ViewAxis(1:2, (x = 2, y = 1))
        for data in ([11, 22, 33, 44], Int[])
            layout = PartitionedAxis(2, record)
            source = ComponentVector(data, Axis(records = ViewAxis(1:length(data), layout)))
            @test length(source.records) == length(data) ÷ 2
            result = merge(ComponentVector(prefix = 7, records = [0]), source)
            @test getaxes(result) == (Axis(prefix = 1, records = ViewAxis(2:(length(data) + 1), PartitionedAxis(2, (x = 1, y = 2)))),)
            @test length(result.records) == length(data) ÷ 2
            if !isempty(data)
                @test size(result.records[1]) == (2,)
                @test (source.records[1].x, source.records[1].y) == (22, 11)
                @test (result.records[1].x, result.records[1].y) == (22, 11)
                @test (result.records[2].x, result.records[2].y) == (44, 33)
                result.records[2].y = 99
                @test getdata(result) == [7, 22, 11, 44, 99]
                @test source.records[2].y === 33
            end
        end
    end

    @testset "Pack the same sliced layout for zero and one record" begin
        record = PartitionedAxis(4, (sub = ViewAxis(Base.Slice(2:3), (x = 2, y = 1)), first = 1, last = 4))
        expected_record = PartitionedAxis(4, (sub = ViewAxis(1:2, (x = 1, y = 2)), first = 3, last = 4))
        for (data, span, expected_data) in ((Int[], 2:1, [7]), ([11, 12, 13, 14], 2:5, [7, 13, 12, 11, 14]))
            @testset "$(length(data) ÷ 4) records" begin
                x = ComponentVector(data, Axis(records = ViewAxis(1:length(data), record)))
                if !isempty(data)
                    @test NamedTuple(x.records[1].sub) == (x = 13, y = 12)
                end
                merged = merge(ComponentVector(prefix = 7), x)
                @test getdata(merged) == expected_data
                @test getaxes(merged) == (Axis(prefix = 1, records = ViewAxis(span, expected_record)),)
                if isempty(data)
                    @test isempty(merged.records)
                else
                    @test length(merged.records) == 1
                    @test NamedTuple(merged.records[1].sub) == (x = 13, y = 12)
                    @test (merged.records[1].first, merged.records[1].last) == (11, 14)
                end
            end
        end
    end

    @testset "Pack empty named partitions from their layout" begin
        prefix = ComponentVector(prefix = 7)
        wide = PartitionedAxis(1_000_000, (block = 1:1_000_000,))
        source = ComponentVector(Int[], Axis(records = ViewAxis(1:0, wide)))
        result = merge(prefix, source)
        @test getdata(result) == [7]
        @test isempty(result.records)
        @test getaxes(result) == (
            Axis(prefix = 1, records = ViewAxis(2:1, PartitionedAxis(1_000_000, (block = ViewAxis(1:1_000_000, Shaped1DAxis((1_000_000,))),)))),
        )
        @test (@allocated merge(prefix, source)) < 256 * 1024

        nested = ViewAxis(
            1:6,
            (
                # A populated record rebases the slice to 1:3.
                sub = ViewAxis(Base.Slice(2:4), (tail = 3, front = 1:2)),
                parts = ViewAxis(5:6, PartitionedAxis(1, (x = 1,))),
                first = 1,
            )
        )
        source = ComponentVector(Int[], Axis(records = ViewAxis(1:0, PartitionedAxis(6, nested))))
        result = merge(prefix, source)
        @test isempty(result.records)
        @test getaxes(result) == (
            Axis(
                prefix = 1, records = ViewAxis(
                    2:1, PartitionedAxis(
                        6, (
                            sub = ViewAxis(1:3, (tail = 1, front = ViewAxis(2:3, Shaped1DAxis((2,))))),
                            parts = ViewAxis(4:5, PartitionedAxis(1, (x = 1,))),
                            first = 6,
                        )
                    )
                )
            ),
        )

        invalid = PartitionedAxis(3, (u = 1:2, v = 2:2))
        overlap = ComponentVector(Int[], Axis(records = ViewAxis(1:0, invalid)))
        @test_throws r"records.*overlap" merge(prefix, overlap)
    end

    @testset "Named ViewAxis detects shared positions" begin
        record = ViewAxis(1:2, (u = 1, v = 1))
        for layout in (record, PartitionedAxis(2, record))
            source = ComponentVector([11, 22], Axis(a = ViewAxis(1:2, layout)))
            @test_throws r"a.*overlap" merge(ComponentVector(prefix = 7), source)
        end
    end

    @testset "Preserve readable integer shape dimensions" begin
        shape = ShapedAxis((Int32(2), UInt(2)))
        source = ComponentVector(
            collect(1:8),
            Axis(matrix = ViewAxis(1:4, shape), records = ViewAxis(5:8, PartitionedAxis(4, shape)))
        )
        result = merge(ComponentVector(prefix = 7), source)
        @test result.matrix == source.matrix == [1 3; 2 4]
        @test result.records[1] == source.records[1] == [5 7; 6 8]
        @test size(result.records[1]) == (2, 2)
    end

    @testset "Validate partition shapes before reading records" begin
        for data in ([11, 22, 33], Int[]), shape in ((2, 2), (2,), (4,))
            layout = PartitionedAxis(3, ShapedAxis(shape))
            source = ComponentVector(data, Axis(records = ViewAxis(1:length(data), layout)))
            @test_throws ArgumentError merge(source, ComponentVector(prefix = 7))
            @test_throws r"records.*shape.*width" merge(source, ComponentVector(prefix = 7))
        end
    end

    @testset "Reject partitions whose records cannot keep their width" begin
        record_axis = PartitionedAxis(2, (x = 1,))
        for data in ([10, 20], Int[])
            source = ComponentVector(data, Axis(records = ViewAxis(1:length(data), record_axis)))
            @test_throws ArgumentError merge(source, ComponentVector(y = 2))
        end
    end

    @testset "Reject array-valued scalar slots" begin
        wrapped = ComponentVector([[10, 20]], Axis(sub = ViewAxis(1, (label = 1,))))
        @test wrapped.sub.label === 10
        @test_throws ArgumentError merge(wrapped, wrapped)
    end

    @testset "Reject overlapping selections in winning nested fields" begin
        aliased = ComponentVector([42], Axis(a = ViewAxis(1:1, (u = 1, v = 1))))
        @test size(aliased.a) == (1,)
        aliased.a.u = 43
        @test aliased.a.v === 43
        replaced = ComponentVector(a = (old = 99,))
        @test_throws ArgumentError merge(replaced, aliased)

        overlapping = ComponentVector([10, 20, 30], Axis(a = ViewAxis(1:3, (u = 1:2, v = 2:3))))
        @test_throws ArgumentError merge(replaced, overlapping)

        # The names have distinct local indices, but the gather repeats a source slot.
        gathered = ComponentVector([42], Axis(a = ViewAxis(SVector(1, 1), (u = 1, v = 2))))
        @test_throws ArgumentError merge(replaced, gathered)

        @test merge(aliased) === aliased
        @test merge_with_axis_check(aliased, replaced) == replaced
    end
end
