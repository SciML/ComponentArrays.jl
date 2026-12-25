include("shared/test_setup.jl")

@test @ballocated($ca.c.a.a) == 0
@test @ballocated(@view $ca[:c]) == 0
@test @ballocated(@view $cmat[:c, :c]) == 0

@testset "View inference with runtime integer on a flat axis" begin
    colview(x, i) = view(x, Val(:a), i)
    rowview(x, i) = view(x, i, Val(:a))
    ax = getaxes(ComponentArray(a = [1, 2], b = 3))[1]
    data = reshape(collect(1:15), 3, 5)
    matrix = ComponentMatrix(data, ax, FlatAxis())
    cols = @inferred colview(matrix, 2)
    @test cols == [4, 5]
    @test cols == view(matrix, Val(:a), Val(2))
    for i in (Int8(2), Int16(2), Int32(2), Int128(2), UInt8(2), UInt(2), BigInt(2))
        cols_i = @inferred colview(matrix, i)
        @test cols_i == cols
        @test cols_i == view(matrix, Val(:a), Val(2))
    end
    @test_throws BoundsError colview(matrix, Int32(6))
    @test_throws ArgumentError colview(matrix, true)
    cols[1] = -4
    @test data[1, 2] == -4
    @test_throws BoundsError colview(matrix, 6)

    matrix = ComponentMatrix(permutedims(data), FlatAxis(), ax)
    @test (@inferred rowview(matrix, 3)) == [7, 8]
    for i in (Int8(3), Int16(3), Int32(3), Int128(3), UInt8(3), UInt(3), BigInt(3))
        @test (@inferred rowview(matrix, i)) == [7, 8]
    end
    @test_throws BoundsError rowview(matrix, Int32(6))
    @test_throws ArgumentError rowview(matrix, true)
end

f = (out, x) -> (out .= x .+ x)
out = deepcopy(ca)
@test @ballocated($f($out, $ca)) == 0
