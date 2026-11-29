using ComponentArrays
using Test

@testset "ComponentVector merge" begin
    @testset "Replace a whole nested component" begin
        left = ComponentVector(a = (u = 1, v = 2))
        right = ComponentVector(a = (u = 5, w = 7))
        merged = merge(left, right)
        @test keys(merged) == (:a,)
        @test NamedTuple(merged.a) == (u = 5, w = 7)
        @test getdata(merged) == [5, 7]
        @test getaxes(merged) == (Axis(a = ViewAxis(1:2, (u = 1, w = 2))),)
    end

    @testset "Resize an existing component" begin
        left = ComponentVector(a = 1, tail = 9, nested = (x = 10, y = 11))
        right = ComponentVector(a = (u = 5.0, v = 6.0), fresh = 8)
        merged = merge(left, right)
        @test keys(merged) == (:a, :tail, :nested, :fresh)
        @test NamedTuple(merged.a) == (u = 5.0, v = 6.0)
        @test merged.tail == 9.0
        @test NamedTuple(merged.nested) == (x = 10.0, y = 11.0)
        @test merged.fresh == 8.0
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
        merged = merge(left, right)
        @test keys(merged) == (:a, :matrix, :parts)
        @test merged.matrix == [2 4; 3 5]
        @test NamedTuple(merged.parts[1]) == (x = 6, y = 7)
        @test NamedTuple(merged.parts[2]) == (x = 8, y = 9)
        @test getdata(merged) == collect(1:9)
        @test getaxes(merged) == (
            Axis(
                a = 1, matrix = ViewAxis(2:5, ShapedAxis((2, 2))),
                parts = ViewAxis(6:9, PartitionedAxis(2, (x = 1, y = 2)))
            ),
        )
    end

    @testset "Preserve bare scalar indices" begin
        for index in (Int32(1), UInt(1), CartesianIndex(1))
            right = ComponentVector([42], Axis(a = index))
            merged = merge(ComponentVector(prefix = 7), right)
            @test right.a === 42
            @test merged.a === 42
            @test getaxes(merged) == (Axis(prefix = 1, a = 2),)
        end
    end

    @testset "Empty inputs" begin
        empty = ComponentVector{Float64}()
        vector = ComponentVector(a = 2)
        @test merge(empty) === empty
        for merged in (merge(empty, vector), merge(vector, empty))
            @test NamedTuple(merged) === (a = 2.0,)
            @test getdata(merged) == [2.0]
            @test getaxes(merged) == (Axis(a = 1),)
        end
        merged = merge(ComponentVector{Int}(), empty)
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

    @testset "Three inputs" begin
        first = ComponentVector(a = 1, b = 2)
        second = ComponentVector(a = 3, c = 4)
        third = ComponentVector(a = 5, d = 6)
        @test NamedTuple(merge(first, second, third)) == (a = 5, b = 2, c = 4, d = 6)
    end

    @testset "Four inputs" begin
        first = ComponentVector(a = 1, b = 2)
        second = ComponentVector(a = 3, c = 4)
        third = ComponentVector(a = 5, d = 6)
        fourth = ComponentVector(a = 7, e = 8)
        @test NamedTuple(merge(first, second, third, fourth)) ==
            (a = 7, b = 2, c = 4, d = 6, e = 8)
    end

    @testset "Convert directly to the final promoted type" begin
        large = Int64(2)^53 + 1
        merged = merge(
            ComponentVector(a = large), ComponentVector(b = 0.0),
            ComponentVector(c = big"0.0")
        )
        @test eltype(merged) === BigFloat
        @test NamedTuple(merged) == (a = BigFloat(large), b = big"0.0", c = big"0.0")
        @test NamedTuple(
            merge(ComponentVector(a = -1), ComponentVector(b = UInt(2)), ComponentVector(c = 3.0))
        ) === (a = -1.0, b = 2.0, c = 3.0)
    end
end
