using ComponentArrays
using Test

@testset "merge" begin
    @testset "scalars and promotion" begin
        c1 = ComponentArray(a = 1.2, b = 2.3)
        c2 = ComponentArray(a = 1, h = 4)
        m = merge(c1, c2)
        @test keys(m) == (:a, :b, :h)
        @test getdata(m) == [1.0, 2.3, 4.0]
        @test eltype(m) == Float64
        m = merge(c2, c1)
        @test keys(m) == (:a, :h, :b)
        @test getdata(m) == [1.2, 4.0, 2.3]
        @test merge(c1) === c1
    end

    @testset "nested components are replaced whole" begin
        m = merge(ComponentArray(a = (u = 1, v = 2)), ComponentArray(a = (u = 5, w = 7)))
        @test keys(m) == (:a,)
        @test keys(m.a) == (:u, :w)
        @test getdata(m) == [5, 7]
        @test m.a.u == 5
        @test m.a.w == 7
        @test_throws Exception m.a.v
    end

    @testset "replacement that changes size" begin
        x = ComponentArray(a = 1, tail = 9)
        y = ComponentArray(a = (u = 5, v = 6), fresh = 8)
        m = merge(x, y)
        @test keys(m) == (:a, :tail, :fresh)
        @test getdata(m) == [5, 6, 9, 8]
        @test m.a == ComponentArray(u = 5, v = 6)
        @test m.tail == 9
        @test m.fresh == 8

        m = merge(y, x)
        @test keys(m) == (:a, :fresh, :tail)
        @test getdata(m) == [1, 8, 9]
        @test m.a == 1
        @test m.fresh == 8
        @test m.tail == 9
    end

    @testset "unchanged and added shaped/nested components keep their axes" begin
        x = ComponentArray(a = 1, b = (c = [1, 2], d = 3.0), z = 0)
        y = ComponentArray(a = 10, m = [1 2; 3 4], p = (q = 5, r = [6, 7]))
        m = merge(x, y)
        @test keys(m) == (:a, :b, :z, :m, :p)
        @test getdata(m) == [10, 1, 2, 3, 0, 1, 3, 2, 4, 5, 6, 7]
        @test m.a == 10
        @test m.b.c == [1, 2]
        @test m.b.d == 3.0
        @test m.z == 0
        @test m.m == [1 2; 3 4]
        @test m.m isa AbstractMatrix
        @test m.p.q == 5
        @test m.p.r == [6, 7]
        @test getaxes(m.b) == getaxes(x.b)
        @test getaxes(m.p) == getaxes(y.p)
        @test getaxes(m)[1] == Axis(
            a = 1,
            b = ViewAxis(2:4, Axis(c = ViewAxis(1:2, Shaped1DAxis((2,))), d = 3)),
            z = 5,
            m = ViewAxis(6:9, ShapedAxis((2, 2))),
            p = ViewAxis(10:12, Axis(q = 1, r = ViewAxis(2:3, Shaped1DAxis((2,))))),
        )
    end

    @testset "empty inputs" begin
        e = ComponentVector{Float64}()
        x = ComponentArray(a = 1, b = [2, 3])
        m = merge(e, x)
        @test keys(m) == (:a, :b)
        @test getdata(m) == [1.0, 2.0, 3.0]
        @test m.b == [2.0, 3.0]
        m = merge(x, e)
        @test keys(m) == (:a, :b)
        @test getdata(m) == [1.0, 2.0, 3.0]
        m = merge(e, e)
        @test isempty(m)
        @test eltype(m) == Float64
    end

    @testset "three or more inputs" begin
        c1 = ComponentArray(a = 1, b = 2)
        c2 = ComponentArray(c = 3, a = 4)
        c3 = ComponentArray(d = 5, b = 6)
        c4 = ComponentArray(e = 7, a = 8)
        m3 = merge(c1, c2, c3)
        @test keys(m3) == (:a, :b, :c, :d)
        @test getdata(m3) == [4, 6, 3, 5]
        m4 = merge(c1, c2, c3, c4)
        @test keys(m4) == (:a, :b, :c, :d, :e)
        @test getdata(m4) == [8, 6, 3, 5, 7]
        @test m4 == merge(merge(merge(c1, c2), c3), c4)
    end

    @testset "inference" begin
        c1 = ComponentArray(a = 1.0, b = [1.0, 2.0])
        c2 = ComponentArray(b = [3.0, 4.0, 5.0], c = 2.0)
        @inferred merge(c1, c2)
    end
end
