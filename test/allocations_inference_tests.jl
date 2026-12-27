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
    cols[1] = -4
    @test data[1, 2] == -4
    @test_throws BoundsError colview(matrix, 6)

    matrix = ComponentMatrix(permutedims(data), FlatAxis(), ax)
    @test (@inferred rowview(matrix, 3)) == [7, 8]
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

f = (out, x) -> (out .= x .+ x)
out = deepcopy(ca)
@test @ballocated($f($out, $ca)) == 0
