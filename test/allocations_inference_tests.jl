include("shared/test_setup.jl")

@test @ballocated($ca.c.a.a) == 0
@test @ballocated(@view $ca[:c]) == 0
@test @ballocated(@view $cmat[:c, :c]) == 0

@testset "Partitioned NamedTuple construction allocations" begin
    input = (a = fill((p = 1.0, q = ones(3)), 30),)
    @test @ballocated(ComponentArray($input)) < 24 * 1024
end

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

@testset "getindex and maybeview inference with runtime integer on a flat axis" begin
    colget(x, i) = x[Val(:a), i]
    rowget(x, i) = x[i, Val(:a)]
    colscalar(x, i) = x[Val(:b), i]
    colget_sym(x, i) = x[:a, i]
    rowget_sym(x, i) = x[i, :a]
    colmv(x, i) = Base.maybeview(x, Val(:a), i)
    rowmv(x, i) = Base.maybeview(x, i, Val(:a))

    ax = getaxes(ComponentArray(a = [1, 2], b = 3))[1]
    data = reshape(collect(1:15), 3, 5)
    matrix = ComponentMatrix(data, ax, FlatAxis())

    cols = @inferred colget(matrix, 2)
    @test cols == [4, 5]
    @test cols == matrix[Val(:a), Val(2)]
    cols[1] = -4
    @test data[1, 2] == 4
    @test (@inferred colscalar(matrix, 2)) == 6
    @test (@inferred colget_sym(matrix, 2)) == [4, 5]
    @test_throws BoundsError colget(matrix, 6)

    mcols = @inferred colmv(matrix, 2)
    @test mcols == [4, 5]
    @test mcols == view(matrix, Val(:a), 2)
    mcols[1] = -4
    @test data[1, 2] == -4
    data[1, 2] = 4
    @test_throws BoundsError colmv(matrix, 6)

    tmatrix = ComponentMatrix(permutedims(data), FlatAxis(), ax)
    @test (@inferred rowget(tmatrix, 3)) == [7, 8]
    @test (@inferred rowget_sym(tmatrix, 3)) == [7, 8]
    @test (@inferred rowmv(tmatrix, 3)) == [7, 8]
    @test_throws BoundsError rowget(tmatrix, 6)
end

struct MixedIndexTestAxis <: AbstractAxis{(left = 1:2, right = 3:5)} end

@testset "Mixed symbolic and runtime integer indices on named axes" begin
    colget(x, i) = x[Val(:a), i]
    rowget(x, i) = x[i, :a]
    colscalar(x, i) = x[Val(:b), i]
    colview(x, i) = view(x, Val(:a), i)
    colmv(x, i) = Base.maybeview(x, :a, i)

    ax = getaxes(ComponentArray(a = [1, 2], b = 3))[1]
    other = Axis(left = 1:2, right = 3:5)
    data = reshape(collect(1:15), 3, 5)
    matrix = ComponentMatrix(data, ax, other)
    i = Ref(2)

    cols = @inferred colget(matrix, i[])
    @test cols == [4, 5]
    cols[1] = -4
    @test data[1, 2] == 4
    @test (@inferred colscalar(matrix, i[])) == 6
    @test @ballocated($colscalar($matrix, ($i)[])) == 0
    @test_throws BoundsError colget(matrix, 6)
    @test colget(matrix, Int16(2)) == matrix[Val(:a), Val(Int16(2))]

    cols_view = @inferred colview(matrix, i[])
    cols_maybeview = @inferred colmv(matrix, i[])
    cols_view[1] = -4
    @test cols_maybeview[1] == data[1, 2] == -4
    @test_throws BoundsError colview(matrix, 6)

    transposed = ComponentMatrix(permutedims(data), other, ax)
    @test (@inferred rowget(transposed, 3)) == [7, 8]
    @test_throws BoundsError rowget(transposed, 6)

    empty_rows = ComponentMatrix(zeros(Int, 0, 5), Axis(a = 1:0), other)
    @test isempty(@inferred colget(empty_rows, i[]))

    @test ComponentArrays.toviewindex(MixedIndexTestAxis(), i[]) === Val(2)
end

f = (out, x) -> (out .= x .+ x)
out = deepcopy(ca)
@test @ballocated($f($out, $ca)) == 0
